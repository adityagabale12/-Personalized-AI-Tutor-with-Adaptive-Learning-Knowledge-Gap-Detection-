"""
============================================================
utils/pdf_processor.py
PDF Upload & Pre-processing Utilities

Handles file validation, saving, and triggering the
RAG ingestion pipeline (chunking + FAISS indexing).
============================================================
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

from loguru import logger

import database.db_manager as db
from core.rag_pipeline import (
    load_and_chunk_pdf,
    build_faiss_index,
    extract_topics_from_chunks,
)

# ─── Config ────────────────────────────────────────────────
UPLOAD_DIR   = Path("data/pdfs")
MAX_FILE_MB  = 50
ALLOWED_EXTS = {".pdf"}


def validate_pdf(file_bytes: bytes, filename: str) -> Tuple[bool, str]:
    """
    Validate uploaded file: extension, size, and PDF magic bytes.

    Returns: (is_valid, error_message)
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        return False, f"Only PDF files are accepted. Got: {ext}"

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        return False, f"File too large: {size_mb:.1f} MB (max {MAX_FILE_MB} MB)"

    # PDF magic bytes: %PDF
    if not file_bytes.startswith(b"%PDF"):
        return False, "File does not appear to be a valid PDF."

    return True, ""


def save_uploaded_pdf(file_bytes: bytes, filename: str) -> str:
    """
    Save uploaded PDF to disk. Returns absolute file path.
    Adds a short hash suffix to prevent collisions.
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    short_hash = hashlib.md5(file_bytes).hexdigest()[:8]
    stem       = Path(filename).stem
    safe_name  = f"{stem}_{short_hash}.pdf"
    dest       = UPLOAD_DIR / safe_name
    dest.write_bytes(file_bytes)
    logger.info(f"Saved PDF: {dest}")
    return str(dest)


def ingest_pdf(file_bytes: bytes, filename: str,
               subject: str = "") -> Dict:
    """
    Full PDF ingestion pipeline:
      1. Validate
      2. Save to disk
      3. Chunk with LangChain splitter
      4. Build FAISS vector index
      5. Extract topics
      6. Register in SQLite

    Returns:
        {success, doc_id, filename, page_count,
         chunk_count, topics, error}
    """
    # ── Validate ─────────────────────────────────────────
    valid, err = validate_pdf(file_bytes, filename)
    if not valid:
        return {"success": False, "error": err}

    # ── Save ─────────────────────────────────────────────
    pdf_path = save_uploaded_pdf(file_bytes, filename)

    try:
        # ── Chunk ────────────────────────────────────────
        logger.info(f"Starting ingestion for: {filename}")
        chunks, page_count = load_and_chunk_pdf(pdf_path)

        if not chunks:
            return {"success": False, "error": "PDF appears to be empty or unreadable."}

        # ── Index ────────────────────────────────────────
        # Use a hash of the path as doc_id (stable across re-uploads)
        doc_id = hashlib.md5(pdf_path.encode()).hexdigest()[:16]
        index_path = build_faiss_index(chunks, doc_id)

        # ── Topics ───────────────────────────────────────
        topics = extract_topics_from_chunks(chunks)

        # ── Register ─────────────────────────────────────
        registered_id = db.register_document(
            filename    = filename,
            subject     = subject or _infer_subject(filename),
            page_count  = page_count,
            chunk_count = len(chunks),
            index_path  = index_path,
            topics      = topics,
        )

        logger.info(
            f"✅ Ingestion complete: {filename} | "
            f"{page_count} pages | {len(chunks)} chunks | "
            f"{len(topics)} topics detected"
        )
        return {
            "success":     True,
            "doc_id":      registered_id,
            "filename":    filename,
            "page_count":  page_count,
            "chunk_count": len(chunks),
            "topics":      topics,
            "error":       None,
        }

    except Exception as e:
        logger.error(f"Ingestion failed for {filename}: {e}")
        # Clean up partial files
        try:
            Path(pdf_path).unlink(missing_ok=True)
        except Exception:
            pass
        return {"success": False, "error": str(e)}


def delete_document(doc_id: str) -> bool:
    """Remove a document's PDF and FAISS index from disk."""
    doc = db.get_document(doc_id)
    if not doc:
        return False
    try:
        # Remove FAISS index folder
        idx = Path(doc["index_path"])
        if idx.exists():
            shutil.rmtree(idx)
        return True
    except Exception as e:
        logger.warning(f"Could not delete document files: {e}")
        return False


def _infer_subject(filename: str) -> str:
    """Heuristic: extract subject from filename keywords."""
    name_lower = filename.lower()
    keywords   = {
        "math":    "Mathematics",
        "physics": "Physics",
        "chem":    "Chemistry",
        "bio":     "Biology",
        "hist":    "History",
        "cs":      "Computer Science",
        "eng":     "Engineering",
        "econ":    "Economics",
    }
    for kw, subject in keywords.items():
        if kw in name_lower:
            return subject
    return "General"
