"""
============================================================
core/quiz_generator.py
Adaptive Quiz Generation Engine

Generates MCQs from document context at beginner / medium /
hard difficulty.  Uses the shared LLM backend.
============================================================
"""

from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS
from loguru import logger

from core.rag_pipeline import retrieve_relevant_chunks, build_context_string
from core.llm_backend  import get_llm_pipeline


# ─── Difficulty config ─────────────────────────────────────

DIFFICULTY_CONFIG = {
    "easy": {
        "n_questions": 5,
        "bloom":       "recall",
        "instruction": "Create straightforward recall questions testing basic definitions and facts.",
    },
    "medium": {
        "n_questions": 6,
        "bloom":       "application",
        "instruction": "Create application questions where students apply concepts to scenarios.",
    },
    "hard": {
        "n_questions": 8,
        "bloom":       "synthesis",
        "instruction": "Create challenging questions requiring analysis or synthesis of multiple concepts.",
    },
}

LEVEL_TO_DIFFICULTY = {
    "beginner":     "easy",
    "intermediate": "medium",
    "advanced":     "hard",
}


# ─── Public API ────────────────────────────────────────────

def generate_quiz(
    topic: str,
    vectorstore: FAISS,
    student_level: str = "intermediate",
    difficulty_override: Optional[str] = None,
    n_questions: Optional[int] = None,
) -> List[Dict]:
    """
    Generate multiple-choice questions on *topic* from the FAISS index.

    Returns a list of question dicts:
      {text, options, correct_answer, explanation, topic, difficulty}
    """
    difficulty = difficulty_override or LEVEL_TO_DIFFICULTY.get(student_level, "medium")
    config     = DIFFICULTY_CONFIG[difficulty]
    n          = n_questions or config["n_questions"]

    chunks  = retrieve_relevant_chunks(topic, vectorstore, top_k=6)
    context = build_context_string(chunks)

    if not context.strip():
        logger.warning(f"No context for topic: {topic}")
        return _fallback_questions(topic, difficulty, n)

    prompt    = _build_prompt(topic, context, difficulty, config, n)
    questions = _call_llm(prompt, topic, difficulty, n)

    logger.info(f"Generated {len(questions)} {difficulty} questions on '{topic}'")
    return questions


# ─── Prompt ────────────────────────────────────────────────

def _build_prompt(topic: str, context: str, difficulty: str,
                  config: Dict, n: int) -> str:
   return f"""
You are an AI quiz generator.

Generate {n} multiple choice questions from the provided context.

RULES:
- Each question must have 4 options.
- Mention the correct answer clearly.
- Avoid repeated questions.
- Keep questions simple and educational.
- Use ONLY the provided context.

Context:
{context}

FORMAT:

Q1. Question text
A. Option
B. Option
C. Option
D. Option
Answer: A
"""


# ─── LLM call + JSON parse ────────────────────────────────

def _call_llm(prompt: str, topic: str, difficulty: str, n: int) -> List[Dict]:
    try:
        pipe   = get_llm_pipeline()
        result = pipe(prompt, max_new_tokens=1024, truncation=True)
        raw    = result[0]["generated_text"].strip()
        return _parse_json(raw, topic, difficulty)
    except Exception as e:
        logger.warning(f"LLM quiz generation failed: {e}. Using fallback.")
        return _fallback_questions(topic, difficulty, n)


def _parse_json(raw: str, topic: str, difficulty: str) -> List[Dict]:
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    m   = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        qs = json.loads(m.group())
        return [q for q in qs if _valid(q, topic, difficulty)]
    except json.JSONDecodeError:
        return []


def _valid(q: Dict, topic: str, difficulty: str) -> bool:
    if not all(k in q for k in ["text", "options", "correct_answer", "explanation"]):
        return False
    if len(q.get("options", [])) != 4:
        return False
    if q["correct_answer"] not in q["options"]:
        return False
    q.setdefault("topic",      topic)
    q.setdefault("difficulty", difficulty)
    return True


# ─── Fallback template ────────────────────────────────────

def _fallback_questions(topic: str, difficulty: str, n: int) -> List[Dict]:
    base = {
        "text":           f"What is the main concept covered under '{topic}'?",
        "options":        [
            "A) The primary definition or principle",
            "B) An unrelated concept",
            "C) A contradictory idea",
            "D) None of the above",
        ],
        "correct_answer": "A) The primary definition or principle",
        "explanation":    f"This tests recall of the core idea in {topic}.",
        "topic":          topic,
        "difficulty":     difficulty,
    }
    return [dict(base) for _ in range(n)]


# ─── Scoring ──────────────────────────────────────────────

def score_quiz(questions: List[Dict], student_answers: List[str]) -> Dict:
    """
    Score a completed quiz.

    Returns:
        score_pct, n_correct, n_total, per_question, topic_scores
    """
    if not questions:
        return {"score_pct": 0, "n_correct": 0, "n_total": 0,
                "per_question": [], "topic_scores": {}}

    per_q:  List[Dict]       = []
    t_res:  Dict[str, Dict]  = {}

    for q, ans in zip(questions, student_answers):
        correct = (str(ans).strip().lower() ==
                   str(q.get("correct_answer", "")).strip().lower())
        topic   = q.get("topic", "General")

        per_q.append({
            "question":       q["text"],
            "student_answer": ans,
            "correct_answer": q.get("correct_answer", ""),
            "is_correct":     correct,
            "explanation":    q.get("explanation", ""),
            "topic":          topic,
        })

        t_res.setdefault(topic, {"correct": 0, "total": 0})
        t_res[topic]["total"]   += 1
        t_res[topic]["correct"] += int(correct)

    n_correct = sum(1 for p in per_q if p["is_correct"])
    score_pct = round((n_correct / len(questions)) * 100, 1)
    topic_scores = {
        t: round((v["correct"] / v["total"]) * 100, 1)
        for t, v in t_res.items()
    }

    return {
        "score_pct":    score_pct,
        "n_correct":    n_correct,
        "n_total":      len(questions),
        "per_question": per_q,
        "topic_scores": topic_scores,
    }
