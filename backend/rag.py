import hashlib
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa
import pymupdf as fitz
from sqlmodel import delete, select

from .db import IndexedDocument, PROJECT_ROOT, get_session, utc_now_iso

UPLOAD_DIR = PROJECT_ROOT / "backend" / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

LANCEDB_DIR = PROJECT_ROOT / "backend" / "lancedb_data"
LANCEDB_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_EMBEDDING_DIR = PROJECT_ROOT / "backend" / "models" / "all-MiniLM-L6-v2"
TABLE_NAME = "textbook_chunks"
EMBEDDING_DIM = 384

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it",
    "its", "me", "my", "of", "on", "or", "our", "should", "so", "that",
    "the", "their", "them", "there", "these", "they", "this", "to", "us",
    "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "you", "your",
}

_model_lock = threading.Lock()
_embedding_model = None
_lancedb_lock = threading.Lock()
_lancedb_table = None

# In-memory caches invalidated by file stat / file_hash or index deletion
_verified_files_cache: dict[str, tuple[int, int, str]] = {}
_book_chunks_cache: dict[str, tuple[str, list[dict[str, Any]]]] = {}
_indexing_progress_lock = threading.Lock()
_indexing_progress: dict[str, dict[str, Any]] = {}


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    with _model_lock:
        if _embedding_model is not None:
            return _embedding_model

        if LOCAL_EMBEDDING_DIR.is_dir():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        from sentence_transformers import SentenceTransformer

        if LOCAL_EMBEDDING_DIR.is_dir():
            _embedding_model = SentenceTransformer(
                str(LOCAL_EMBEDDING_DIR),
                device="cpu",
                local_files_only=True,
            )
        else:
            model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            _embedding_model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        return _embedding_model


def warmup_rag() -> None:
    try:
        _get_embedding_model()
        _get_lancedb_table()
    except Exception:
        pass


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = _get_embedding_model()
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vec.tolist() for vec in vectors]


@lru_cache(maxsize=256)
def _embed_query_cached(query: str) -> tuple[float, ...]:
    vec = embed_texts([query])[0]
    return tuple(vec)


def _get_lancedb_table():
    global _lancedb_table
    if _lancedb_table is not None:
        return _lancedb_table

    db = lancedb.connect(str(LANCEDB_DIR))
    schema = pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("filename", pa.string()),
            pa.field("file_hash", pa.string()),
            pa.field("page_number", pa.int32()),
            pa.field("chunk_index", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
        ]
    )
    if TABLE_NAME in db.table_names():
        _lancedb_table = db.open_table(TABLE_NAME)
    else:
        _lancedb_table = db.create_table(TABLE_NAME, schema=schema)
    return _lancedb_table


def _compute_file_hash(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _set_indexing_progress(filename: str, status: str, current_page: int = 0, total_pages: int = 0, message: str = "") -> None:
    with _indexing_progress_lock:
        if status in {"ready", "error"}:
            _indexing_progress.pop(filename, None)
        else:
            _indexing_progress[filename] = {
                "status": status,
                "currentPage": current_page,
                "totalPages": total_pages,
                "message": message,
            }


def get_indexing_progress_map() -> dict[str, dict[str, Any]]:
    with _indexing_progress_lock:
        return {k: dict(v) for k, v in _indexing_progress.items()}


def _clean_page_text(raw: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def extract_pdf_pages(
    file_path: Path,
    progress_cb=None,
) -> tuple[int, list[dict[str, Any]]]:
    if not file_path.is_file():
        raise FileNotFoundError(f"Book not found: {file_path.name}")

    try:
        with fitz.open(file_path) as document:
            if document.needs_pass:
                raise ValueError("This PDF is password-protected.")
            page_count = document.page_count
            pages: list[dict[str, Any]] = []
            for page_num, page in enumerate(document, start=1):
                if progress_cb and (page_num == 1 or page_num % 5 == 0 or page_num == page_count):
                    progress_cb(page_num, page_count)
                text = _clean_page_text(page.get_text("text") or "")
                if text:
                    pages.append({"page_number": page_num, "text": text})
    except fitz.FileDataError as exc:
        raise ValueError("Could not read this PDF file. It may be corrupted.") from exc

    if not pages:
        raise ValueError(
            "No selectable text was found in this PDF. Scanned image-only PDFs are not readable without OCR."
        )
    return page_count, pages


def chunk_pages(
    pages: list[dict[str, Any]],
    filename: str,
    file_hash: str,
    chunk_size: int = 700,
    overlap: int = 140,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    chunk_counter = 0

    for page in pages:
        page_num = page["page_number"]
        text = page["text"]
        if len(text) <= chunk_size:
            chunks.append(
                {
                    "chunk_id": f"{filename}::p{page_num}::c{chunk_counter}",
                    "filename": filename,
                    "file_hash": file_hash,
                    "page_number": page_num,
                    "chunk_index": chunk_counter,
                    "text": text,
                }
            )
            chunk_counter += 1
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                window = text[start:end]
                boundary = max(
                    window.rfind("\n\n"),
                    window.rfind(". "),
                    window.rfind("? "),
                    window.rfind("! "),
                    window.rfind("। "),
                )
                if boundary > int(chunk_size * 0.45):
                    end = start + boundary + 1

            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "chunk_id": f"{filename}::p{page_num}::c{chunk_counter}",
                        "filename": filename,
                        "file_hash": file_hash,
                        "page_number": page_num,
                        "chunk_index": chunk_counter,
                        "text": piece,
                    }
                )
                chunk_counter += 1

            if end >= text_len:
                break
            start = max(start + 1, end - overlap)

    return chunks


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def remove_book_index(filename: str) -> None:
    _verified_files_cache.pop(filename, None)
    _book_chunks_cache.pop(filename, None)
    _set_indexing_progress(filename, "ready")
    with _lancedb_lock:
        table = _get_lancedb_table()
        try:
            table.delete(f"filename = '{_escape_sql_literal(filename)}'")
        except Exception:
            pass
    with get_session() as session:
        session.exec(delete(IndexedDocument).where(IndexedDocument.filename == filename))
        session.commit()


def clear_all_indexes() -> None:
    global _lancedb_table
    _verified_files_cache.clear()
    _book_chunks_cache.clear()
    with _indexing_progress_lock:
        _indexing_progress.clear()
    with _lancedb_lock:
        _lancedb_table = None
        db = lancedb.connect(str(LANCEDB_DIR))
        if TABLE_NAME in db.table_names():
            db.drop_table(TABLE_NAME)
    with get_session() as session:
        session.exec(delete(IndexedDocument))
        session.commit()


def _ensure_indexed_fast(filename: str) -> str:
    """Fast-path check using (size, mtime_ns) before hashing or indexing."""
    file_path = UPLOAD_DIR / Path(filename).name
    if not file_path.is_file():
        raise FileNotFoundError(f"Book not found: {filename}")

    st = file_path.stat()
    cached = _verified_files_cache.get(filename)
    if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
        return cached[2]

    res = index_book(filename, force=False)
    return res["file_hash"]


def index_book(filename: str, force: bool = False) -> dict[str, Any]:
    file_path = UPLOAD_DIR / Path(filename).name
    if not file_path.is_file():
        raise FileNotFoundError(f"Book not found: {filename}")

    st = file_path.stat()
    if not force:
        cached = _verified_files_cache.get(filename)
        if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
            with get_session() as session:
                record = session.get(IndexedDocument, filename)
                if record and record.status == "ready" and record.chunk_count > 0:
                    return {
                        "filename": filename,
                        "file_hash": cached[2],
                        "status": "ready",
                        "page_count": record.page_count,
                        "chunk_count": record.chunk_count,
                        "reused": True,
                    }

    file_hash = _compute_file_hash(file_path)

    if not force:
        with get_session() as session:
            record = session.get(IndexedDocument, filename)
            if record and record.file_hash == file_hash and record.status == "ready" and record.chunk_count > 0:
                _verified_files_cache[filename] = (st.st_size, st.st_mtime_ns, file_hash)
                return {
                    "filename": filename,
                    "file_hash": file_hash,
                    "status": "ready",
                    "page_count": record.page_count,
                    "chunk_count": record.chunk_count,
                    "reused": True,
                }

    try:
        _set_indexing_progress(filename, "indexing", 0, 0, "Extracting textbook pages…")
        page_count, pages = extract_pdf_pages(
            file_path,
            progress_cb=lambda cur, total: _set_indexing_progress(
                filename, "indexing", cur, total, f"Reading page {cur} of {total}…"
            ),
        )
        _set_indexing_progress(filename, "indexing", page_count, page_count, "Generating local embeddings…")
        chunks = chunk_pages(pages, filename=filename, file_hash=file_hash)
        vectors = embed_texts([c["text"] for c in chunks])
        rows = [{**chunk, "vector": vec} for chunk, vec in zip(chunks, vectors)]
    except Exception as exc:
        _set_indexing_progress(filename, "error")
        with get_session() as session:
            record = session.get(IndexedDocument, filename)
            if record is None:
                record = IndexedDocument(
                    filename=filename,
                    file_hash=file_hash,
                    page_count=0,
                    chunk_count=0,
                    status="error",
                    error_message=str(exc),
                    indexed_at=utc_now_iso(),
                )
                session.add(record)
            else:
                record.file_hash = file_hash
                record.status = "error"
                record.error_message = str(exc)
                record.indexed_at = utc_now_iso()
            session.commit()
        raise

    with _lancedb_lock:
        table = _get_lancedb_table()
        try:
            table.delete(f"filename = '{_escape_sql_literal(filename)}'")
        except Exception:
            pass
        if rows:
            table.add(rows)

    with get_session() as session:
        record = session.get(IndexedDocument, filename)
        if record is None:
            record = IndexedDocument(
                filename=filename,
                file_hash=file_hash,
                page_count=page_count,
                chunk_count=len(rows),
                status="ready",
                error_message="",
                indexed_at=utc_now_iso(),
            )
            session.add(record)
        else:
            record.file_hash = file_hash
            record.page_count = page_count
            record.chunk_count = len(rows)
            record.status = "ready"
            record.error_message = ""
            record.indexed_at = utc_now_iso()
        session.commit()

    _verified_files_cache[filename] = (st.st_size, st.st_mtime_ns, file_hash)
    _book_chunks_cache[filename] = (
        file_hash,
        [
            {
                "chunk_id": c["chunk_id"],
                "filename": c["filename"],
                "page_number": c["page_number"],
                "chunk_index": c["chunk_index"],
                "text": c["text"],
            }
            for c in chunks
        ],
    )
    _set_indexing_progress(filename, "ready")

    return {
        "filename": filename,
        "file_hash": file_hash,
        "status": "ready",
        "page_count": page_count,
        "chunk_count": len(rows),
        "reused": False,
    }


def start_background_indexing(filename: str) -> None:
    _set_indexing_progress(filename, "indexing", 0, 0, "Queued for background indexing…")

    def _worker():
        try:
            index_book(filename, force=True)
        except Exception:
            pass

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()


def get_index_status_map() -> dict[str, dict[str, Any]]:
    with get_session() as session:
        rows = session.exec(select(IndexedDocument)).all()
    status_map = {
        row.filename: {
            "status": row.status,
            "page_count": row.page_count,
            "chunk_count": row.chunk_count,
            "error": row.error_message,
            "indexed_at": row.indexed_at,
        }
        for row in rows
    }
    for fname, prog in get_indexing_progress_map().items():
        status_map[fname] = {
            **status_map.get(fname, {}),
            "status": "indexing",
            "progress": prog,
        }
    return status_map


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9\u0900-\u0dff]+", text.lower())
    return {tok for tok in tokens if len(tok) > 2 and tok not in _STOP_WORDS}


def retrieve_relevant_chunks(
    query: str,
    filename: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if filename:
        _ensure_indexed_fast(filename)
    else:
        for pdf_path in sorted(UPLOAD_DIR.glob("*.pdf")):
            try:
                _ensure_indexed_fast(pdf_path.name)
            except Exception:
                continue

    query_vec = list(_embed_query_cached(query))
    candidate_limit = max(top_k * 3, 12)

    with _lancedb_lock:
        table = _get_lancedb_table()
        search = table.search(query_vec)
        if filename:
            search = search.where(f"filename = '{_escape_sql_literal(filename)}'")
        results = search.limit(candidate_limit).to_list()

    if not results:
        return []

    query_keywords = _tokenize_keywords(query)
    scored: list[dict[str, Any]] = []
    for item in results:
        distance = float(item.get("_distance", 2.0))
        cosine_sim = max(-1.0, min(1.0, 1.0 - (distance / 2.0)))
        text_tokens = _tokenize_keywords(item["text"])
        overlap_count = len(query_keywords & text_tokens) if query_keywords else 0
        keyword_ratio = (overlap_count / len(query_keywords)) if query_keywords else 0.0
        combined_score = cosine_sim + (0.25 * keyword_ratio)
        scored.append(
            {
                "chunk_id": item["chunk_id"],
                "filename": item["filename"],
                "page_number": int(item["page_number"]),
                "chunk_index": int(item["chunk_index"]),
                "text": item["text"],
                "cosine_similarity": round(cosine_sim, 4),
                "keyword_overlap": overlap_count,
                "score": round(combined_score, 4),
            }
        )

    scored.sort(key=lambda row: row["score"], reverse=True)
    return scored[:top_k]


def get_book_chunks(filename: str, max_chunks: int | None = None) -> list[dict[str, Any]]:
    file_hash = _ensure_indexed_fast(filename)
    cached = _book_chunks_cache.get(filename)
    if cached and cached[0] == file_hash:
        rows = cached[1]
    else:
        with _lancedb_lock:
            table = _get_lancedb_table()
            rows = (
                table.search()
                .where(f"filename = '{_escape_sql_literal(filename)}'")
                .select(["chunk_id", "filename", "page_number", "chunk_index", "text"])
                .limit(10000)
                .to_list()
            )
        rows.sort(key=lambda r: (int(r["page_number"]), int(r["chunk_index"])))
        _book_chunks_cache[filename] = (file_hash, rows)

    if max_chunks is not None:
        return rows[:max_chunks]
    return rows
