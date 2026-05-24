"""
============================================================
core/gap_detector.py
Knowledge Gap Detection Engine

Analyses student quiz performance and Q&A interaction patterns
to identify weak concepts and topics needing reinforcement.
============================================================
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Dict, List, Tuple

from loguru import logger

import database.db_manager as db


# ─── Thresholds ────────────────────────────────────────────
GAP_THRESHOLD_MASTERY   = 60.0   # Below this mastery % → gap exists
GAP_THRESHOLD_MIN_TRIES = 2      # Minimum attempts before flagging a gap
SEVERE_GAP_THRESHOLD    = 0.7    # gap_score ≥ 0.7 → severe / priority-1


# ─── Primary Gap Analysis ──────────────────────────────────

def detect_gaps_from_quiz(
    student_id: str,
    quiz_attempt: Dict,
    questions: List[Dict],
    student_answers: List[str],
) -> List[Dict]:
    """
    Analyse a completed quiz to detect knowledge gaps.

    Args:
        student_id      — UUID of the student
        quiz_attempt    — Row from quiz_attempts table
        questions       — List of question dicts (text, options, correct, topic)
        student_answers — Student's submitted answers

    Returns:
        List of gap dicts: {topic, subtopic, gap_score, severity}
    """
    topic_stats: Dict[str, Dict] = defaultdict(
        lambda: {"correct": 0, "total": 0, "wrong_qids": []}
    )

    for i, (q, ans) in enumerate(zip(questions, student_answers)):
        topic    = q.get("topic", quiz_attempt.get("topic", "General"))
        subtopic = q.get("subtopic", "")
        correct  = str(ans).strip().lower() == str(q.get("correct_answer", "")).strip().lower()

        topic_stats[topic]["total"] += 1
        if correct:
            topic_stats[topic]["correct"] += 1
        else:
            topic_stats[topic]["wrong_qids"].append(str(i))

        # Update rolling topic progress in DB
        db.upsert_topic_progress(student_id, topic, correct)

    # Convert stats → gap records
    detected_gaps = []
    for topic, stats in topic_stats.items():
        if stats["total"] == 0:
            continue
        accuracy  = stats["correct"] / stats["total"]
        gap_score = round(1.0 - accuracy, 4)       # 0 = perfect, 1 = zero correct

        if stats["total"] >= 1 and gap_score > 0.3:  # Only flag meaningful gaps
            subtopic = ""
            db.upsert_knowledge_gap(
                student_id   = student_id,
                topic        = topic,
                subtopic     = subtopic,
                gap_score    = gap_score,
                evidence_ids = stats["wrong_qids"],
            )
            detected_gaps.append({
                "topic":     topic,
                "subtopic":  subtopic,
                "gap_score": gap_score,
                "severity":  _classify_severity(gap_score),
                "accuracy":  round(accuracy * 100, 1),
            })

    detected_gaps.sort(key=lambda x: x["gap_score"], reverse=True)
    logger.info(f"Detected {len(detected_gaps)} gaps for student {student_id}")
    return detected_gaps


def detect_gaps_from_interactions(student_id: str) -> List[Dict]:
    """
    Analyse Q&A interaction history to detect conceptual gaps.

    Looks for:
    - Topics with low confidence answers
    - Topics asked about multiple times (confusion signal)
    - Topics with similar repeated questions (unresolved confusion)
    """
    interactions = db.get_student_interactions(student_id, limit=100)
    if not interactions:
        return []

    topic_confidence: Dict[str, List[float]] = defaultdict(list)
    topic_frequency:  Dict[str, int]          = defaultdict(int)

    for record in interactions:
        topics     = json.loads(record.get("topics_covered") or "[]")
        confidence = record.get("confidence") or 0.5

        for topic in topics:
            topic_confidence[topic].append(confidence)
            topic_frequency[topic]  += 1

    gaps = []
    for topic, confidences in topic_confidence.items():
        avg_conf = sum(confidences) / len(confidences)
        freq     = topic_frequency[topic]

        # Low confidence + high frequency = likely gap
        gap_score = _compute_interaction_gap_score(avg_conf, freq)
        if gap_score > 0.3:
            db.upsert_knowledge_gap(
                student_id   = student_id,
                topic        = topic,
                subtopic     = "",
                gap_score    = gap_score,
                evidence_ids = [],
            )
            gaps.append({
                "topic":        topic,
                "gap_score":    gap_score,
                "severity":     _classify_severity(gap_score),
                "avg_confidence": round(avg_conf, 3),
                "frequency":    freq,
            })

    gaps.sort(key=lambda x: x["gap_score"], reverse=True)
    return gaps[:10]


# ─── Gap Score Helpers ─────────────────────────────────────

def _compute_interaction_gap_score(avg_confidence: float,
                                    frequency: int) -> float:
    """
    Heuristic gap score from interaction patterns.
    Low confidence  → higher gap.
    High frequency  → slight upward nudge (repeated confusion).
    """
    base        = 1.0 - avg_confidence                         # 0–1
    freq_bonus  = min(0.2, (frequency - 1) * 0.05)            # Up to +0.2
    return round(min(1.0, base + freq_bonus), 4)


def _classify_severity(gap_score: float) -> str:
    """Map gap_score → human-readable severity label."""
    if gap_score >= 0.75:
        return "critical"
    elif gap_score >= 0.5:
        return "high"
    elif gap_score >= 0.3:
        return "medium"
    else:
        return "low"


# ─── Adaptive Level Calculator ────────────────────────────

def calculate_adaptive_level(student_id: str) -> str:
    """
    Determine the student's current difficulty level based on
    recent quiz performance and topic mastery.

    Returns: 'beginner' | 'intermediate' | 'advanced'
    """
    quiz_history = db.get_quiz_history(student_id)
    if len(quiz_history) < 2:
        return "beginner"          # Not enough data yet

    # Use last 5 quizzes
    recent = quiz_history[:5]
    avg_score = sum(q["score"] or 0 for q in recent) / len(recent)

    # Topic mastery
    progress = db.get_topic_progress(student_id)
    if progress:
        avg_mastery = sum(t["mastery_score"] for t in progress) / len(progress)
    else:
        avg_mastery = 0.0

    combined = (avg_score * 0.6) + (avg_mastery * 0.4)

    if combined >= 75:
        level = "advanced"
    elif combined >= 45:
        level = "intermediate"
    else:
        level = "beginner"

    # Persist updated level
    db.update_student_level(student_id, level)
    logger.info(f"Student {student_id} level → {level} (combined={combined:.1f})")
    return level


# ─── Gap Summary For Display ──────────────────────────────

def get_gap_summary(student_id: str) -> Dict:
    """
    Build a structured gap summary for the UI dashboard.
    """
    gaps    = db.get_knowledge_gaps(student_id)
    progress = db.get_topic_progress(student_id)

    critical = [g for g in gaps if g["gap_score"] >= 0.75]
    high     = [g for g in gaps if 0.5 <= g["gap_score"] < 0.75]
    medium   = [g for g in gaps if 0.3 <= g["gap_score"] < 0.5]

    # Topics never studied (not in progress table)
    studied_topics = {p["topic"] for p in progress}
    # weak mastery topics
    weak = [p for p in progress if p["mastery_score"] < GAP_THRESHOLD_MASTERY
            and p["attempts"] >= GAP_THRESHOLD_MIN_TRIES]

    return {
        "total_gaps":    len(gaps),
        "critical":      critical,
        "high":          high,
        "medium":        medium,
        "weak_topics":   weak,
        "all_gaps":      gaps,
    }
