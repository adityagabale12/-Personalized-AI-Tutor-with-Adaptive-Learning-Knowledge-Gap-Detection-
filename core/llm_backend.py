"""
============================================================
core/llm_backend.py
Shared LLM backend — single lazy-loaded pipeline instance
used by both qa_engine.py and quiz_generator.py.
Avoids cross-module circular imports.
============================================================
"""

from loguru import logger

_pipeline = None


def get_llm_pipeline():
    """
    Lazy-load google/flan-t5-base once per process.
    Runs on CPU — no GPU required.

    To swap for a stronger model, replace only this function.
    """
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline as hf_pipeline
        logger.info("Loading LLM (google/flan-t5-base)…")
        _pipeline = hf_pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=512,
            do_sample=False,
        )
        logger.info("✅ LLM ready.")
    return _pipeline
