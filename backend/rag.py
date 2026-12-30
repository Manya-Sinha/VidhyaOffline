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

from .db import IndexedDocument, PROJECT_ROOT, RecentQuizQuestion, get_session, utc_now_iso
from .ocr import is_ocr_available, ocr_pdf_page, release_ocr_engines

UPLOAD_DIR = PROJECT_ROOT / "backend" / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

LANCEDB_DIR = PROJECT_ROOT / "backend" / "lancedb_data"
LANCEDB_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR = PROJECT_ROOT / "backend" / "models"
MULTILINGUAL_MINILM_DIR = MODELS_DIR / "paraphrase-multilingual-MiniLM-L12-v2"
MULTILINGUAL_E5_DIR = MODELS_DIR / "multilingual-e5-small"
MINILM_DIR = MODELS_DIR / "all-MiniLM-L6-v2"
TABLE_NAME = "textbook_chunks"
EMBEDDING_DIM = 384
MIN_SELECTABLE_PAGE_CHARS = 25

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
_active_embedding_id = ""
_lancedb_lock = threading.Lock()
_lancedb_table = None

# In-memory caches invalidated by file stat / file_hash or index deletion
_verified_files_cache: dict[str, tuple[int, int, str, str]] = {}
_book_chunks_cache: dict[str, tuple[str, list[dict[str, Any]]]] = {}
_indexing_progress_lock = threading.Lock()
_indexing_progress: dict[str, dict[str, Any]] = {}


def _resolve_embedding_source() -> tuple[str, str]:
    """Return (embedding_id, local_dir_or_hf_name) preferring paraphrase-multilingual-MiniLM-L12-v2 when installed."""
    env_model = os.getenv("EMBEDDING_MODEL", "").strip()
    if env_model:
        candidate_dir = MODELS_DIR / Path(env_model).name
        if candidate_dir.is_dir() and (candidate_dir / "config.json").is_file():
            return candidate_dir.name, str(candidate_dir)
        if Path(env_model).is_dir():
            return Path(env_model).name, env_model

    if MULTILINGUAL_MINILM_DIR.is_dir() and (MULTILINGUAL_MINILM_DIR / "config.json").is_file():
        return "paraphrase-multilingual-MiniLM-L12-v2", str(MULTILINGUAL_MINILM_DIR)
    if MULTILINGUAL_E5_DIR.is_dir() and (MULTILINGUAL_E5_DIR / "config.json").is_file():
        return "multilingual-e5-small", str(MULTILINGUAL_E5_DIR)
    if MINILM_DIR.is_dir() and (MINILM_DIR / "config.json").is_file():
        return "all-MiniLM-L6-v2", str(MINILM_DIR)
    fallback = env_model or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    return fallback.split("/")[-1], fallback


def get_active_embedding_id() -> str:
    emb_id, _ = _resolve_embedding_source()
    return emb_id


def _is_e5_model(emb_id: str) -> bool:
    return "e5" in emb_id.lower()


def _get_embedding_model():
    global _embedding_model, _active_embedding_id
    emb_id, source = _resolve_embedding_source()
    if _embedding_model is not None and _active_embedding_id == emb_id:
        return _embedding_model

    with _model_lock:
        emb_id, source = _resolve_embedding_source()
        if _embedding_model is not None and _active_embedding_id == emb_id:
            return _embedding_model

        if Path(source).is_dir():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        from sentence_transformers import SentenceTransformer

        _embedding_model = SentenceTransformer(
            source,
            device="cpu",
            local_files_only=True,
        )
        _active_embedding_id = emb_id
        _embed_query_cached.cache_clear()
        return _embedding_model


def warmup_rag() -> None:
    try:
        _get_embedding_model()
        with _lancedb_lock:
            _get_lancedb_table_unlocked()
    except Exception:
        pass


def embed_texts(texts: list[str], *, is_query: bool = False) -> list[list[float]]:
    if not texts:
        return []
    model = _get_embedding_model()
    emb_id = _active_embedding_id or get_active_embedding_id()
    if _is_e5_model(emb_id):
        prefix = "query: " if is_query else "passage: "
        inputs = [t if t.startswith(("query: ", "passage: ")) else f"{prefix}{t}" for t in texts]
    else:
        inputs = texts
    vectors = model.encode(
        inputs,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vec.tolist() for vec in vectors]


@lru_cache(maxsize=256)
def _embed_query_cached(query: str, emb_id: str) -> tuple[float, ...]:
    vec = embed_texts([query], is_query=True)[0]
    return tuple(vec)


def _lancedb_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("filename", pa.string()),
            pa.field("file_hash", pa.string()),
            pa.field("embedding_model", pa.string()),
            pa.field("page_number", pa.int32()),
            pa.field("chunk_index", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
        ]
    )


def _get_lancedb_table_unlocked():
    """Caller MUST hold _lancedb_lock."""
    global _lancedb_table
    if _lancedb_table is not None:
        return _lancedb_table

    db = lancedb.connect(str(LANCEDB_DIR))
    expected_schema = _lancedb_schema()
    if TABLE_NAME in db.table_names():
        table = db.open_table(TABLE_NAME)
        if "embedding_model" not in table.schema.names:
            # Safe schema upgrade: preserve existing rows and backfill legacy embedding_model tag.
            rows = table.to_arrow().to_pylist()
            db.drop_table(TABLE_NAME)
            upgraded_rows = [
                {**row, "embedding_model": row.get("embedding_model") or "all-MiniLM-L6-v2"}
                for row in rows
            ]
            table = db.create_table(TABLE_NAME, schema=expected_schema)
            if upgraded_rows:
                table.add(upgraded_rows)
        _lancedb_table = table
    else:
        _lancedb_table = db.create_table(TABLE_NAME, schema=expected_schema)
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
    enable_ocr: bool = True,
) -> tuple[int, list[dict[str, Any]]]:
    if not file_path.is_file():
        raise FileNotFoundError(f"Book not found: {file_path.name}")

    ocr_ready = enable_ocr and is_ocr_available()
    used_ocr_any = False
    try:
        with fitz.open(file_path) as document:
            if document.needs_pass:
                raise ValueError("This PDF is password-protected.")
            page_count = document.page_count
            pages: list[dict[str, Any]] = []
            for page_num, page in enumerate(document, start=1):
                if progress_cb and (page_num == 1 or page_num % 5 == 0 or page_num == page_count):
                    progress_cb(page_num, page_count, False)
                selectable = _clean_page_text(page.get_text("text") or "")
                used_ocr = False
                text = selectable

                # Run offline OCR when a page is scanned/image-only or has almost no selectable text.
                if enable_ocr and len(selectable) < MIN_SELECTABLE_PAGE_CHARS:
                    has_images = bool(page.get_images(full=False))
                    if has_images or not selectable:
                        if progress_cb:
                            progress_cb(page_num, page_count, True)
                        ocr_text = _clean_page_text(ocr_pdf_page(page))
                        if len(ocr_text) > len(selectable):
                            text = ocr_text
                            used_ocr = True
                            used_ocr_any = True

                if text:
                    pages.append({"page_number": page_num, "text": text, "ocr": used_ocr})
    except fitz.FileDataError as exc:
        raise ValueError("Could not read this PDF file. It may be corrupted.") from exc
    finally:
        if used_ocr_any:
            release_ocr_engines()

    if not pages:
        hint = (
            "No readable text was found in this scanned PDF."
            if ocr_ready
            else "No selectable text was found in this PDF and offline OCR models are not installed."
        )
        raise ValueError(hint)
    return page_count, pages


def chunk_pages(
    pages: list[dict[str, Any]],
    filename: str,
    file_hash: str,
    embedding_model: str,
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
                    "embedding_model": embedding_model,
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
                        "embedding_model": embedding_model,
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
        table = _get_lancedb_table_unlocked()
        try:
            table.delete(f"filename = '{_escape_sql_literal(filename)}'")
        except Exception:
            pass
    with get_session() as session:
        session.exec(delete(IndexedDocument).where(IndexedDocument.filename == filename))
        session.exec(delete(RecentQuizQuestion).where(RecentQuizQuestion.filename == filename))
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
        session.exec(delete(RecentQuizQuestion))
        session.commit()


def _ensure_indexed_fast(filename: str) -> str:
    """Fast-path check using (size, mtime_ns, active_embedding_model) before hashing or re-indexing."""
    file_path = UPLOAD_DIR / Path(filename).name
    if not file_path.is_file():
        raise FileNotFoundError(f"Book not found: {filename}")

    active_emb = get_active_embedding_id()
    st = file_path.stat()
    cached = _verified_files_cache.get(filename)
    if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns and cached[3] == active_emb:
        return cached[2]

    res = index_book(filename, force=False)
    return res["file_hash"]


def _reembed_existing_chunks_if_needed(
    filename: str,
    file_hash: str,
    active_emb: str,
    st: os.stat_result,
) -> dict[str, Any] | None:
    """Safely re-embed existing chunks from LanceDB when only the embedding model changed."""
    with _lancedb_lock:
        table = _get_lancedb_table_unlocked()
        existing_rows = (
            table.search()
            .where(f"filename = '{_escape_sql_literal(filename)}'")
            .select(["chunk_id", "filename", "file_hash", "embedding_model", "page_number", "chunk_index", "text"])
            .limit(10000)
            .to_list()
        )
    if not existing_rows:
        return None
    if any(row.get("file_hash") != file_hash for row in existing_rows):
        return None

    existing_rows.sort(key=lambda r: (int(r["page_number"]), int(r["chunk_index"])))
    _set_indexing_progress(
        filename,
        "indexing",
        0,
        len(existing_rows),
        f"Upgrading search vectors to {active_emb}…",
    )
    vectors = embed_texts([r["text"] for r in existing_rows], is_query=False)
    new_rows = [
        {
            "chunk_id": r["chunk_id"],
            "filename": r["filename"],
            "file_hash": file_hash,
            "embedding_model": active_emb,
            "page_number": int(r["page_number"]),
            "chunk_index": int(r["chunk_index"]),
            "text": r["text"],
            "vector": vec,
        }
        for r, vec in zip(existing_rows, vectors)
    ]
    with _lancedb_lock:
        table = _get_lancedb_table_unlocked()
        try:
            table.delete(f"filename = '{_escape_sql_literal(filename)}'")
        except Exception:
            pass
        if new_rows:
            table.add(new_rows)

    with get_session() as session:
        record = session.get(IndexedDocument, filename)
        if record is not None:
            record.embedding_model = active_emb
            record.chunk_count = len(new_rows)
            record.status = "ready"
            record.error_message = ""
            record.indexed_at = utc_now_iso()
            session.commit()
            page_count = record.page_count
            ocr_pages = int(record.ocr_pages or 0)
        else:
            page_count = len({int(r["page_number"]) for r in new_rows})
            ocr_pages = 0

    _verified_files_cache[filename] = (st.st_size, st.st_mtime_ns, file_hash, active_emb)
    _set_indexing_progress(filename, "ready")
    return {
        "filename": filename,
        "file_hash": file_hash,
        "status": "ready",
        "page_count": page_count,
        "chunk_count": len(new_rows),
        "ocr_pages": ocr_pages,
        "embedding_model": active_emb,
        "reused": False,
        "reindexedForModel": True,
    }


def index_book(filename: str, force: bool = False) -> dict[str, Any]:
    file_path = UPLOAD_DIR / Path(filename).name
    if not file_path.is_file():
        raise FileNotFoundError(f"Book not found: {filename}")

    active_emb = get_active_embedding_id()
    st = file_path.stat()
    if not force:
        cached = _verified_files_cache.get(filename)
        if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns and cached[3] == active_emb:
            with get_session() as session:
                record = session.get(IndexedDocument, filename)
                if record and record.status == "ready" and record.chunk_count > 0:
                    return {
                        "filename": filename,
                        "file_hash": cached[2],
                        "status": "ready",
                        "page_count": record.page_count,
                        "chunk_count": record.chunk_count,
                        "ocr_pages": record.ocr_pages,
                        "embedding_model": active_emb,
                        "reused": True,
                    }

    file_hash = _compute_file_hash(file_path)

    if not force:
        with get_session() as session:
            record = session.get(IndexedDocument, filename)
            if record and record.file_hash == file_hash and record.status == "ready" and record.chunk_count > 0:
                if (record.embedding_model or "all-MiniLM-L6-v2") == active_emb:
                    _verified_files_cache[filename] = (st.st_size, st.st_mtime_ns, file_hash, active_emb)
                    return {
                        "filename": filename,
                        "file_hash": file_hash,
                        "status": "ready",
                        "page_count": record.page_count,
                        "chunk_count": record.chunk_count,
                        "ocr_pages": record.ocr_pages,
                        "embedding_model": active_emb,
                        "reused": True,
                    }
                # Safe re-index when embedding model upgraded (no PDF re-OCR needed).
                reembedded = _reembed_existing_chunks_if_needed(filename, file_hash, active_emb, st)
                if reembedded is not None:
                    return reembedded

    try:
        _set_indexing_progress(filename, "indexing", 0, 0, "Extracting textbook pages…")
        page_count, pages = extract_pdf_pages(
            file_path,
            progress_cb=lambda cur, total, is_ocr: _set_indexing_progress(
                filename,
                "indexing",
                cur,
                total,
                f"Running offline OCR on scanned page {cur} of {total}…"
                if is_ocr
                else f"Reading page {cur} of {total}…",
            ),
        )
        ocr_pages = sum(1 for p in pages if p.get("ocr"))
        _set_indexing_progress(filename, "indexing", page_count, page_count, f"Generating local embeddings ({active_emb})…")
        chunks = chunk_pages(pages, filename=filename, file_hash=file_hash, embedding_model=active_emb)
        vectors = embed_texts([c["text"] for c in chunks], is_query=False)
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
                    embedding_model=active_emb,
                    ocr_pages=0,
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
        table = _get_lancedb_table_unlocked()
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
                embedding_model=active_emb,
                ocr_pages=ocr_pages,
                status="ready",
                error_message="",
                indexed_at=utc_now_iso(),
            )
            session.add(record)
        else:
            record.file_hash = file_hash
            record.page_count = page_count
            record.chunk_count = len(rows)
            record.embedding_model = active_emb
            record.ocr_pages = ocr_pages
            record.status = "ready"
            record.error_message = ""
            record.indexed_at = utc_now_iso()
        session.commit()

    _verified_files_cache[filename] = (st.st_size, st.st_mtime_ns, file_hash, active_emb)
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
        "ocr_pages": ocr_pages,
        "embedding_model": active_emb,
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
            "ocr_pages": row.ocr_pages,
            "embedding_model": row.embedding_model,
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

    _get_embedding_model()
    emb_id = _active_embedding_id or get_active_embedding_id()
    query_vec = list(_embed_query_cached(query, emb_id))
    candidate_limit = max(top_k * 3, 12)

    with _lancedb_lock:
        table = _get_lancedb_table_unlocked()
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
                "embedding_model": item.get("embedding_model") or emb_id,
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
            table = _get_lancedb_table_unlocked()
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
