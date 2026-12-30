import time
from pathlib import Path

import pymupdf as fitz
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from ..rag import (
    UPLOAD_DIR,
    clear_all_indexes,
    extract_pdf_pages,
    get_index_status_map,
    index_book,
    remove_book_index,
    start_background_indexing,
)

router = APIRouter()

SYNC_INDEX_MAX_BYTES = 350 * 1024


def _document_path(filename: str) -> Path:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid PDF filename")

    upload_root = UPLOAD_DIR.resolve()
    document = (UPLOAD_DIR / safe_name).resolve()
    if document.parent != upload_root:
        raise HTTPException(status_code=400, detail="Invalid PDF filename")
    return document


@router.get("/api/documents")
async def list_documents():
    index_map = get_index_status_map()
    documents = []
    for path in sorted(UPLOAD_DIR.glob("*.pdf"), key=lambda item: item.name.lower()):
        if not path.is_file():
            continue
        idx_info = index_map.get(path.name, {})
        documents.append(
            {
                "filename": path.name,
                "size": path.stat().st_size,
                "indexed": idx_info.get("status") == "ready",
                "indexStatus": idx_info.get("status", "pending"),
                "indexProgress": idx_info.get("progress"),
                "pageCount": idx_info.get("page_count", 0),
                "chunkCount": idx_info.get("chunk_count", 0),
                "ocrPages": idx_info.get("ocr_pages", 0),
                "embeddingModel": idx_info.get("embedding_model", ""),
                "indexError": idx_info.get("error", ""),
            }
        )
    return {"documents": documents}


@router.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf") or (
        file.content_type and file.content_type not in {"application/pdf", "application/octet-stream"}
    ):
        raise HTTPException(status_code=400, detail="Choose a PDF file")

    file_path = _document_path(filename)
    if file_path.exists():
        raise HTTPException(status_code=409, detail="A book with this filename already exists")

    content = await file.read()
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=400, detail="The selected file is not a valid PDF")
    file_path.write_bytes(content)

    # Large PDFs index in the background with live progress polling so upload stays responsive.
    if len(content) > SYNC_INDEX_MAX_BYTES:
        start_background_indexing(filename)
        return {
            "filename": filename,
            "size": len(content),
            "indexed": False,
            "indexStatus": "indexing",
            "pageCount": 0,
            "chunkCount": 0,
            "ocrPages": 0,
            "indexError": "",
            "message": f"{filename} uploaded. Indexing in background…",
        }

    indexed = False
    page_count = 0
    chunk_count = 0
    ocr_pages = 0
    index_error = ""
    try:
        idx_result = index_book(filename, force=True)
        indexed = True
        page_count = idx_result["page_count"]
        chunk_count = idx_result["chunk_count"]
        ocr_pages = idx_result.get("ocr_pages", 0)
    except Exception as exc:
        index_error = str(exc)

    ocr_note = f" ({ocr_pages} scanned via OCR)" if ocr_pages else ""
    return {
        "filename": filename,
        "size": len(content),
        "indexed": indexed,
        "indexStatus": "ready" if indexed else "error",
        "pageCount": page_count,
        "chunkCount": chunk_count,
        "ocrPages": ocr_pages,
        "indexError": index_error,
        "message": (
            f"Upload and indexing successful ({chunk_count} chunks across {page_count} pages{ocr_note})."
            if indexed
            else f"Uploaded, but indexing warning: {index_error}"
        ),
    }


@router.post("/api/documents/index")
async def reindex_document(filename: str = Query(...), force: bool = Query(default=False)):
    file_path = _document_path(filename)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Book not found")
    try:
        result = index_book(filename, force=force)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@router.get("/api/documents/text")
async def read_document_text(filename: str = Query(...)):
    file_path = _document_path(filename)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Book not found")

    try:
        page_count, pages = extract_pdf_pages(file_path)
    except ValueError as exc:
        detail = str(exc)
        status = 422 if "No selectable text" in detail else 400
        raise HTTPException(status_code=status, detail=detail) from exc
    except fitz.FileDataError as error:
        raise HTTPException(status_code=400, detail="Could not read this PDF") from error

    text = "\n\n".join(f"[Page {page['page_number']}]\n{page['text']}" for page in pages)
    return {
        "filename": filename,
        "page_count": page_count,
        "pages": pages,
        "text": text,
    }


def _safe_unlink_pdf(path: Path) -> None:
    """Retry brief Windows file locks caused by in-progress background indexing before returning 409."""
    for attempt in range(8):
        try:
            path.unlink()
            return
        except PermissionError as exc:
            if attempt == 7:
                raise HTTPException(
                    status_code=409,
                    detail=f"{path.name} is currently being indexed. Please wait a moment and try again.",
                ) from exc
            time.sleep(0.15)


@router.delete("/api/documents")
async def delete_documents(filename: str | None = Query(default=None)):
    if filename is not None:
        file_path = _document_path(filename)
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="Book not found")
        _safe_unlink_pdf(file_path)
        remove_book_index(filename)
        return {"deleted": 1, "filename": filename}

    files = [path for path in UPLOAD_DIR.glob("*.pdf") if path.is_file()]
    for path in files:
        _safe_unlink_pdf(path)
    clear_all_indexes()
    return {"deleted": len(files)}
