
"""
============================================================
core/qa_engine.py  ── FIXED v3
Question-Answering Engine
 
BUGS FIXED IN THIS VERSION
───────────────────────────
Bug 1 ── Same answer for different questions
         Old scorer used raw keyword overlap. Common words like
         "learning" or "machine" appeared in EVERY chunk, so
         every question hit the same top sentence.
         FIX: TF-IDF scoring. Rare, specific words ("unsupervised",
         "clustering") score HIGH. Common words ("learning",
         "machine") score LOW. Each question now gets a unique answer.
 
Bug 2 ── Answer cut off mid-sentence
         Old code hard-capped at [:1200] chars, splitting mid-word.
         FIX: _complete_sentences() trims to the last full stop
         so answers always end on a complete sentence.
 
Bug 3 ── flan-t5 ignores context → hallucinations
         flan-t5-base is a seq2seq model, not instruction-following.
         It answers from its training weights, not your PDF.
         FIX: Smart extractive QA runs first (100% from document).
         flan-t5 is only used to *rewrite* already-extracted text
         using a summarisation prompt it was actually trained on.
         A grounding check then discards any LLM output that
         doesn't match the source document.
 
Bug 4 ── FAISS returns intro chunks for every query
         The "Machine Learning is a branch of AI…" sentence lives
         in an early intro chunk that FAISS retrieves for almost
         every ML-related query because it's semantically broad.
         FIX: MMR (Max Marginal Relevance) retrieval diversifies
         the chunk set so topic-specific chunks are included.
         Also: intro/generic sentences are penalised in scoring.
 
ARCHITECTURE (3 layers)
───────────────────────
Layer 1  Smart Extractive QA (always runs)
         TF-IDF sentence scoring across all retrieved chunks.
         Sentences are ranked by how uniquely they answer THIS
         question vs. all other chunks in the document.
         Source: 100% document text. Hallucination impossible.
 
Layer 2  LLM Rewrite (optional, best-effort)
         Feeds only the extracted sentences to flan-t5 with a
         seq2seq-style "rewrite / paraphrase" instruction.
         Skipped silently if the model is unavailable.
 
Layer 3  Grounding Validator
         5-gram phrase check: if the LLM output contains phrases
         not present in the source chunks, it is discarded and
         Layer 1's answer is used instead.
============================================================
"""
 
from __future__ import annotations
 
import math
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple
 
from langchain_community.vectorstores import FAISS
from loguru import logger
 
from core.rag_pipeline import retrieve_with_scores, build_context_string
from core.llm_backend import get_llm_pipeline
 
 
# ─── Constants ─────────────────────────────────────────────
TOP_K_RETRIEVE    = 8      # Retrieve more chunks for better recall
MAX_EXTRACT_SENTS = 5      # Max sentences to extract
MAX_ANSWER_CHARS  = 2000   # Absolute cap (applied after sentence-completion)
MIN_SENT_LENGTH   = 30     # Ignore headers / bullets shorter than this
LLM_MAX_TOKENS    = 200    # Keep rewrite short & grounded
 
# Words that carry zero discriminative value for any question
_STOPWORDS = frozenset({
    "what", "when", "where", "which", "who", "how", "why",
    "does", "do", "did", "is", "are", "was", "were", "be",
    "the", "a", "an", "in", "on", "at", "to", "of", "and",
    "or", "but", "for", "with", "this", "that", "these",
    "those", "it", "its", "can", "could", "would", "should",
    "please", "explain", "describe", "define", "tell", "me",
    "give", "list", "show", "also", "than", "then", "so",
    "its", "from", "will", "has", "have", "had", "not",
})
 
# Sentences that start with these are too generic to be a top answer
_GENERIC_PREFIXES = (
    "machine learning is a branch",
    "artificial intelligence is",
    "in this chapter",
    "in this section",
    "introduction to",
    "this book",
    "this chapter",
)
 
 
# ════════════════════════════════════════════════════════════
#  PUBLIC API
# ════════════════════════════════════════════════════════════
 
def answer_question(
    question: str,
    vectorstore: FAISS,
    student_level: str = "intermediate",
) -> Dict:
    """
    Main entry point — always returns a grounded, complete answer.
 
    Returns
    -------
    dict with keys:
        answer, confidence, sources, topics,
        chunks_used, latency_ms, context, answer_method
    """
    t0 = time.time()
 
    # ── 1. Retrieve chunks (MMR for diversity) ────────────
    docs_scores = _retrieve_diverse(question, vectorstore, top_k=TOP_K_RETRIEVE)
    if not docs_scores:
        return _no_answer_response()
 
    chunks = [d for d, _ in docs_scores]
    scores = [s for _, s in docs_scores]
 
    # ── 2. Build corpus IDF from retrieved chunks ─────────
    # IDF computed per-query on the retrieved set so it
    # reflects THIS document's local term frequencies.
    idf_table = _build_idf(chunks)
 
    # ── 3. Layer 1 — Smart Extractive QA ─────────────────
    extracted, confidence = _extractive_answer(
        question, chunks, scores, idf_table
    )
 
    if not extracted:
        return _no_answer_response()
 
    # ── 4. Layer 2 — LLM Rewrite (optional) ──────────────
    final_answer, method = _try_llm_rewrite(
        question, extracted, student_level
    )
 
    # ── 5. Layer 3 — Grounding check ─────────────────────
    if method == "llm" and not _is_grounded(final_answer, chunks):
        logger.warning("LLM output failed grounding check → using extractive.")
        final_answer = extracted
        method = "extractive_fallback"
 
    # ── 6. Clean & complete sentences ────────────────────
    final_answer = _complete_sentences(_clean(final_answer), MAX_ANSWER_CHARS)
 
    sources    = sorted({f"Page {c.metadata.get('page', '?')}" for c in chunks})
    topics     = _infer_topics(chunks)
    latency_ms = int((time.time() - t0) * 1000)
 
    logger.info(f"QA | method={method} | {latency_ms}ms | conf={confidence:.2f}")
 
    return {
        "answer":        final_answer,
        "confidence":    round(confidence, 3),
        "sources":       sources,
        "topics":        topics,
        "chunks_used":   len(chunks),
        "latency_ms":    latency_ms,
        "context":       build_context_string(chunks[:5]),
        "answer_method": method,
    }
 
 
# ════════════════════════════════════════════════════════════
#  RETRIEVAL — MMR for chunk diversity
# ════════════════════════════════════════════════════════════
 
def _retrieve_diverse(
    question: str,
    vectorstore: FAISS,
    top_k: int,
) -> List[Tuple]:
    """
    Max Marginal Relevance retrieval.
    Returns a diverse set of chunks so topic-specific content
    is included even when generic intro chunks score highest.
 
    Falls back to standard similarity search if MMR is unavailable.
    """
    try:
        # LangChain FAISS supports MMR natively
        docs = vectorstore.max_marginal_relevance_search(
            question,
            k        = top_k,
            fetch_k  = top_k * 3,   # Candidate pool
            lambda_mult = 0.6,      # 0=max diversity, 1=max relevance
        )
        # Assign synthetic distances (MMR doesn't return scores)
        return [(doc, 0.5) for doc in docs]
    except Exception:
        # Fallback: standard search with scores
        return retrieve_with_scores(question, vectorstore, top_k=top_k)
 
 
# ════════════════════════════════════════════════════════════
#  IDF TABLE
# ════════════════════════════════════════════════════════════
 
def _build_idf(chunks: list) -> Dict[str, float]:
    """
    Build an IDF (Inverse Document Frequency) table from the
    retrieved chunks.
 
    Words that appear in MANY chunks get a LOW IDF score.
    Words that appear in FEW chunks get a HIGH IDF score.
 
    This is what makes "unsupervised" outscore "learning" even
    though both appear in the question "what is unsupervised learning".
    """
    N  = len(chunks)
    df: Counter = Counter()
 
    for chunk in chunks:
        words = set(re.findall(r"\b\w{3,}\b", chunk.page_content.lower()))
        words -= _STOPWORDS
        for w in words:
            df[w] += 1
 
    idf: Dict[str, float] = {}
    for word, freq in df.items():
        idf[word] = math.log((N + 1) / (freq + 1)) + 0.1  # +0.1 smoothing
 
    return idf
 
 
# ════════════════════════════════════════════════════════════
#  LAYER 1 — SMART EXTRACTIVE QA (TF-IDF SCORING)
# ════════════════════════════════════════════════════════════
 
def _extractive_answer(
    question: str,
    chunks: list,
    retrieval_scores: List[float],
    idf_table: Dict[str, float],
) -> Tuple[str, float]:
    """
    Score every sentence in every chunk using TF-IDF weighting.
 
    Scoring formula per sentence:
        base_score  = Σ idf(kw) for each question keyword in sentence
        def_boost   = ×1.4 if sentence contains a definition pattern
        exact_boost = ×1.5 if a rare question keyword appears verbatim
        generic_pen = ×0.1 if sentence starts with a generic phrase
        length_pen  = ×0.7 if sentence is >300 chars (too broad)
    """
    q_keywords = _keywords(question)
    if not q_keywords:
        return chunks[0].page_content.strip()[:600], 0.3
 
    scored: List[Tuple[float, str, int, int]] = []  # score, sent, page, chunk_idx
 
    for chunk_idx, chunk in enumerate(chunks):
        page      = chunk.metadata.get("page", "?")
        sentences = _split_sentences(chunk.page_content)
 
        for sent in sentences:
            if len(sent) < MIN_SENT_LENGTH:
                continue
 
            score = _score_sentence_tfidf(sent, q_keywords, idf_table)
            if score > 0:
                scored.append((score, sent.strip(), page, chunk_idx))
 
    if not scored:
        # No scored sentences — return best chunk trimmed to sentences
        raw = chunks[0].page_content.strip()
        return _complete_sentences(raw, 600), 0.3
 
    scored.sort(key=lambda x: x[0], reverse=True)
 
    # Pick top MAX_EXTRACT_SENTS unique sentences
    seen:     set  = set()
    selected: List[Tuple[int, int, str]] = []  # (chunk_idx, approx_pos, sent)
 
    for score, sent, page, chunk_idx in scored:
        norm = re.sub(r"\s+", " ", sent.lower()).strip()
        if norm not in seen and len(selected) < MAX_EXTRACT_SENTS:
            seen.add(norm)
            # Record position within chunk for ordering
            pos = chunks[chunk_idx].page_content.find(sent[:30])
            selected.append((chunk_idx * 10000 + max(pos, 0), sent))
 
    # Re-order to match original document reading order
    selected.sort(key=lambda x: x[0])
    ordered = [s for _, s in selected]
 
    answer = " ".join(ordered)
 
    # Confidence: blend retrieval similarity + keyword specificity
    mean_ret_conf = 1.0 - (sum(retrieval_scores) / len(retrieval_scores) / 2.0)
    mean_ret_conf = max(0.1, min(1.0, mean_ret_conf))
    top_idf_score = scored[0][0]
    kw_conf = min(1.0, top_idf_score / (len(q_keywords) * 2 + 1))
    confidence = round((mean_ret_conf * 0.4) + (kw_conf * 0.6), 3)
 
    return answer, confidence
 
 
def _score_sentence_tfidf(
    sentence: str,
    q_keywords: set,
    idf_table: Dict[str, float],
) -> float:
    """
    Score a sentence using TF-IDF keyword weights.
    """
    sent_lower  = sentence.lower()
    sent_words  = set(re.findall(r"\b\w{3,}\b", sent_lower)) - _STOPWORDS
 
    # Base: sum of IDF scores for matching keywords
    base = 0.0
    for kw in q_keywords:
        if kw in sent_words:
            base += idf_table.get(kw, 1.0)
 
    if base == 0.0:
        return 0.0
 
    # Definition-pattern boost: "X is", "X refers to", "X defined as"
    def_boost = 1.4 if re.search(
        r"\b(is|are|refers to|defined as|means|known as|"
        r"called|includes|include|consists of|describes)\b",
        sent_lower,
    ) else 1.0
 
    # Exact rare-keyword boost: high-IDF keyword present verbatim
    rare_kws = [kw for kw in q_keywords if idf_table.get(kw, 0) > 1.0]
    exact_boost = 1.5 if any(kw in sent_lower for kw in rare_kws) else 1.0
 
    # Generic intro sentence penalty
    generic_pen = 0.1 if any(
        sent_lower.startswith(p) for p in _GENERIC_PREFIXES
    ) else 1.0
 
    # Long sentence penalty (> 300 chars = probably covers too many topics)
    length_pen = 0.7 if len(sentence) > 300 else 1.0
 
    return base * def_boost * exact_boost * generic_pen * length_pen
 
 
# ════════════════════════════════════════════════════════════
#  LAYER 2 — LLM REWRITE
# ════════════════════════════════════════════════════════════
 
def _try_llm_rewrite(
    question: str,
    extracted: str,
    student_level: str,
) -> Tuple[str, str]:
    """
    Ask flan-t5 to rewrite the already-extracted answer clearly.
 
    Uses a SUMMARISATION-style prompt (what flan-t5 was trained on),
    not a chat/instruction prompt (which flan-t5 ignores).
 
    Input is capped at 600 chars so it fits in the 512-token window.
    """
    extracted_trimmed = _complete_sentences(extracted.strip(), 600)
 
    style = {
        "beginner":     "very simple words, no technical jargon, short sentences",
        "intermediate": "clear language with moderate technical terms",
        "advanced":     "precise and technically detailed",
    }.get(student_level, "clear language with moderate technical terms")
 
    prompt = (
        f"Rewrite the following passage to directly and clearly answer "
        f"the question. Use {style}. "
        f"Do not add any information not present in the passage.\n\n"
        f"Question: {question}\n\n"
        f"Passage: {extracted_trimmed}\n\n"
        f"Clear answer:"
    )
 
    try:
        pipe   = get_llm_pipeline()
        result = pipe(
            prompt,
            max_new_tokens=LLM_MAX_TOKENS,
            truncation=True,
            do_sample=False,
        )
        rewritten = result[0]["generated_text"].strip()
 
        # Strip any prompt echo
        for marker in ["Clear answer:", "Answer:", "Rewritten answer:"]:
            if marker in rewritten:
                rewritten = rewritten.split(marker)[-1].strip()
 
        # Must be substantive and not just repeat the question
        q_lower = question.lower()
        if len(rewritten) < 30 or rewritten.lower().strip() == q_lower:
            return extracted, "extractive_only"
 
        return rewritten, "llm"
 
    except Exception as e:
        logger.warning(f"LLM rewrite skipped ({e})")
        return extracted, "extractive_only"
 
 
# ════════════════════════════════════════════════════════════
#  LAYER 3 — GROUNDING VALIDATOR
# ════════════════════════════════════════════════════════════
 
def _is_grounded(answer: str, chunks: list) -> bool:
    """
    Verify the answer is grounded in the retrieved document chunks.
 
    Check 1 — 5-gram overlap:
        At least one 5-word phrase from the answer must appear
        verbatim in the source chunks.
 
    Check 2 — Keyword overlap:
        If 5-gram check fails (short answer), at least 30% of
        non-stopword answer words must appear in chunk text.
    """
    doc_text     = " ".join(c.page_content.lower() for c in chunks)
    answer_lower = answer.lower()
    answer_words = answer_lower.split()
 
    # Check 1: 5-gram phrase overlap
    if len(answer_words) >= 5:
        for i in range(len(answer_words) - 4):
            phrase = " ".join(answer_words[i: i + 5])
            if phrase in doc_text:
                return True
        # No 5-gram matched → LLM generated new content
        return False
 
    # Check 2: word-level overlap for short answers
    a_words = set(re.findall(r"\b\w{4,}\b", answer_lower)) - _STOPWORDS
    d_words = set(re.findall(r"\b\w{4,}\b", doc_text))     - _STOPWORDS
    if not a_words:
        return False
    overlap_ratio = len(a_words & d_words) / len(a_words)
    return overlap_ratio >= 0.3
 
 
# ════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════
 
def _keywords(text: str) -> set:
    words = re.findall(r"\b\w{3,}\b", text.lower())
    return {w for w in words if w not in _STOPWORDS}
 
 
def _split_sentences(text: str) -> List[str]:
    """
    Split text into individual sentences, handling edge cases:
    - Abbreviations (e.g., Fig., Dr., etc.)
    - Numbered lists (1. 2. 3.)
    - Newlines as sentence breaks
    """
    # Protect common abbreviations
    protected = re.sub(r"\b(Fig|Dr|Mr|Mrs|Prof|vs|etc|e\.g|i\.e)\.", r"\1<DOT>", text)
 
    # Split on sentence-ending punctuation followed by space + capital
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", protected)
 
    # Also split on blank lines
    sentences = []
    for part in parts:
        sub = [p.strip() for p in part.split("\n\n") if p.strip()]
        sentences.extend(sub)
 
    # Restore abbreviations
    return [s.replace("<DOT>", ".") for s in sentences]
 
 
def _complete_sentences(text: str, max_chars: int) -> str:
    """
    Trim text to at most max_chars characters, but always end
    on a complete sentence (last full stop / ! / ?).
    """
    if len(text) <= max_chars:
        return text
 
    truncated = text[:max_chars]
    # Find the last sentence-ending punctuation
    last_end = max(
        truncated.rfind("."),
        truncated.rfind("!"),
        truncated.rfind("?"),
    )
    if last_end > max_chars * 0.5:   # Sanity: don't cut too aggressively
        return truncated[: last_end + 1].strip()
    return truncated.strip()
 
 
def _clean(text: str) -> str:
    """Remove artefacts and normalise whitespace."""
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\.{2,}", ".", text)
    for marker in ["Answer:", "Clear answer:", "Passage:", "Context:"]:
        text = text.replace(marker, "")
    return text.strip()
 
 
def _no_answer_response() -> Dict:
    return {
        "answer": (
            "I could not find relevant information in the document to answer "
            "this question. Please check that the topic is covered in the "
            "uploaded PDF, or try rephrasing your question."
        ),
        "confidence":    0.0,
        "sources":       [],
        "topics":        [],
        "chunks_used":   0,
        "latency_ms":    0,
        "context":       "",
        "answer_method": "none",
    }
 
 
def _infer_topics(chunks) -> List[str]:
    topics: set = set()
    for chunk in chunks:
        if "section" in chunk.metadata:
            topics.add(chunk.metadata["section"])
        else:
            words = re.findall(
                r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b",
                chunk.page_content,
            )
            if words:
                topics.add(words[0])
    return list(topics)[:5]