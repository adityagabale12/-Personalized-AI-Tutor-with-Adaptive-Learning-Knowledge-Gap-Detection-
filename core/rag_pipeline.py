"""
============================================================
core/rag_pipeline.py
RAG Pipeline — PDF Ingestion, FAISS Indexing, Retrieval
Uses: LangChain + FAISS + HuggingFace sentence-transformers
============================================================
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from loguru import logger


# ─── Configuration ─────────────────────────────────────────

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
INDEXES_DIR       = Path("data/indexes")
CHUNK_SIZE        = 300
CHUNK_OVERLAP     = 50
TOP_K_RETRIEVAL   = 5


# ─── Embedding Model (singleton) ──────────────────────────

_embeddings: Optional[HuggingFaceEmbeddings] = None

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Lazy-load the HuggingFace embedding model.
    Uses all-MiniLM-L6-v2: fast, accurate, 384-dim vectors.
    """
    global _embeddings
    if _embeddings is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("✅ Embedding model loaded.")
    return _embeddings


# ─── PDF Ingestion ─────────────────────────────────────────

def load_and_chunk_pdf(pdf_path: str) -> Tuple[List[Document], int]:
    """
    Load a PDF and split it into overlapping chunks.

    Returns:
        chunks     — List of LangChain Document objects
        page_count — Total pages in the PDF
    """
    logger.info(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages  = loader.load()                  # One Document per page
    page_count = len(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators    = ["\n\n", "\n", ". ", " ", ""],
        length_function = len,
    )
    chunks = splitter.split_documents(pages)

    # Enrich each chunk with positional metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"]   = i
        chunk.metadata["source_pdf"] = Path(pdf_path).name

    logger.info(f"Split into {len(chunks)} chunks from {page_count} pages.")
    return chunks, page_count


# ─── FAISS Index Builder ────────────────────────────────────

def build_faiss_index(chunks: List[Document], doc_id: str) -> str:
    """
    Embed all chunks and store them in a FAISS index on disk.

    Args:
        chunks — LangChain Documents
        doc_id — Unique document identifier (used as folder name)

    Returns:
        index_path — Absolute path to the saved FAISS index directory
    """
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    index_path = INDEXES_DIR / doc_id

    embeddings = get_embeddings()
    logger.info(f"Building FAISS index for doc {doc_id} ({len(chunks)} chunks)…")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(index_path))

    logger.info(f"✅ FAISS index saved at: {index_path}")
    return str(index_path)


# ─── FAISS Index Loader ─────────────────────────────────────

_loaded_indexes: Dict[str, FAISS] = {}

def load_faiss_index(index_path: str, doc_id: str) -> FAISS:
    """
    Load a FAISS index from disk (cached in memory after first load).
    """
    if doc_id in _loaded_indexes:
        return _loaded_indexes[doc_id]

    embeddings = get_embeddings()
    logger.info(f"Loading FAISS index from: {index_path}")
    vectorstore = FAISS.load_local(
        index_path, embeddings,
        allow_dangerous_deserialization=True
    )
    _loaded_indexes[doc_id] = vectorstore
    return vectorstore


def clear_index_cache() -> None:
    """Clear the in-memory FAISS cache (call when memory is tight)."""
    _loaded_indexes.clear()


# ─── Semantic Retrieval ────────────────────────────────────

def retrieve_relevant_chunks(
    question: str,
    vectorstore: FAISS,
    top_k: int = TOP_K_RETRIEVAL
) -> List[Document]:
    """
    Perform semantic similarity search against the FAISS index.

    Returns top_k most relevant document chunks for the question.
    """
    docs_and_scores = vectorstore.similarity_search_with_score(
        question, k=top_k
    )
    # Filter out very low-relevance chunks (cosine distance > 1.5)
    filtered = [
        doc for doc, score in docs_and_scores
        if score < 1.5
    ]
    return filtered if filtered else [d for d, _ in docs_and_scores[:2]]


def retrieve_with_scores(
    question: str,
    vectorstore: FAISS,
    top_k: int = TOP_K_RETRIEVAL
) -> List[Tuple[Document, float]]:
    """Retrieve chunks along with their similarity scores."""
    return vectorstore.similarity_search_with_score(question, k=top_k)


# ─── Context Builder ───────────────────────────────────────

def build_context_string(chunks: List[Document]) -> str:
    """
    Concatenate retrieved chunks into a single context block
    for the LLM prompt.
    """
    parts = []
    for i, chunk in enumerate(chunks, 1):
        page = chunk.metadata.get("page", "?")
        parts.append(f"[Excerpt {i} — Page {page}]\n{chunk.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


# ─── Topic Extraction ──────────────────────────────────────

def extract_topics_from_chunks(chunks: List[Document]) -> List[str]:
    """
    Heuristic topic extraction from document chunks.
    Looks for capitalised noun phrases & section headers.
    Returns a deduplicated list of candidate topics.
    """
    import re
    topics = set()
    header_pattern = re.compile(r"^(Chapter|Section|Topic|Unit|\d+\.)\s+(.+)$",
                                 re.IGNORECASE | re.MULTILINE)

    for chunk in chunks[:80]:           # Sample first 80 chunks
        text = chunk.page_content
        matches = header_pattern.findall(text)
        for _, title in matches:
            clean = title.strip().rstrip(":")
            if 3 < len(clean) < 60:
                topics.add(clean.title())

    return sorted(topics)[:20]          # Return top 20 topics
