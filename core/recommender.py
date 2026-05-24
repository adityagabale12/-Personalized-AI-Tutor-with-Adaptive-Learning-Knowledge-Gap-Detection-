"""
============================================================
core/recommender.py
Personalised Learning Path & Topic Recommendation Engine

Combines gap analysis, topic mastery, and study history
to generate prioritised learning recommendations.
============================================================
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from loguru import logger

import database.db_manager as db


# ─── Recommendation Types ─────────────────────────────────

REC_GAP_FILL      = "gap_fill"        # Fix a detected knowledge gap
REC_REINFORCEMENT = "reinforcement"   # Strengthen a fragile topic
REC_ADVANCEMENT   = "advancement"     # Move to a harder topic
REC_REVIEW        = "review"          # Spaced repetition nudge


# ─── Main Recommender ─────────────────────────────────────

def generate_recommendations(student_id: str) -> List[Dict]:
    """
    Build a prioritised list of learning recommendations.

    Strategy:
      Priority 1 — Fill critical knowledge gaps
      Priority 2 — Reinforce topics with declining trend
      Priority 3 — Revisit topics not studied in >7 days
      Priority 4 — Advance to new topics once mastery is high

    Returns a list of recommendation dicts sorted by priority.
    """
    recs = []

    gaps     = db.get_knowledge_gaps(student_id)
    progress = db.get_topic_progress(student_id)
    student  = db.get_student(student_id)

    # ── 1. Gap-fill recommendations ───────────────────────
    for gap in gaps:
        if gap["gap_score"] >= 0.75:
            priority = 1
        elif gap["gap_score"] >= 0.5:
            priority = 2
        else:
            priority = 3

        reason = (
            f"Your accuracy on '{gap['topic']}' needs improvement. "
            f"Current mastery gap score: {round(gap['gap_score'] * 100, 0):.0f}%."
        )
        recs.append({
            "topic":    gap["topic"],
            "reason":   reason,
            "priority": priority,
            "rec_type": REC_GAP_FILL,
            "action":   f"Review the '{gap['topic']}' section and retake a focused quiz.",
        })

    # ── 2. Reinforcement for declining topics ─────────────
    declining = [p for p in progress if p["trend"] == "declining"]
    for topic_prog in declining:
        if not any(r["topic"] == topic_prog["topic"] for r in recs):
            recs.append({
                "topic":    topic_prog["topic"],
                "reason":   (
                    f"Your performance on '{topic_prog['topic']}' has been declining. "
                    f"Current mastery: {topic_prog['mastery_score']:.0f}%."
                ),
                "priority": 3,
                "rec_type": REC_REINFORCEMENT,
                "action":   f"Practise more questions on '{topic_prog['topic']}'.",
            })

    # ── 3. Spaced repetition — topics not studied recently ──
    week_ago = (datetime.utcnow() - timedelta(days=7)).isoformat()
    stale = [
        p for p in progress
        if (p["last_studied"] or "") < week_ago
        and p["mastery_score"] < 80
        and not any(r["topic"] == p["topic"] for r in recs)
    ]
    for topic_prog in stale[:3]:
        recs.append({
            "topic":    topic_prog["topic"],
            "reason":   (
                f"You haven't studied '{topic_prog['topic']}' in over a week. "
                "Spaced repetition helps consolidate memory."
            ),
            "priority": 4,
            "rec_type": REC_REVIEW,
            "action":   f"Do a quick quiz on '{topic_prog['topic']}' to refresh your knowledge.",
        })

    # ── 4. Advancement — topics with high mastery ─────────
    mastered = [
        p for p in progress
        if p["mastery_score"] >= 85
        and p["attempts"] >= 3
        and not any(r["topic"] == p["topic"] for r in recs)
    ]
    for topic_prog in mastered[:2]:
        recs.append({
            "topic":    topic_prog["topic"],
            "reason":   (
                f"You've mastered '{topic_prog['topic']}' ({topic_prog['mastery_score']:.0f}%). "
                "Time to advance to more complex material."
            ),
            "priority": 5,
            "rec_type": REC_ADVANCEMENT,
            "action":   f"Try a hard-difficulty quiz on '{topic_prog['topic']}' or explore related advanced topics.",
        })

    # Sort by priority then alphabetically
    recs.sort(key=lambda r: (r["priority"], r["topic"]))

    # Persist top recommendations to DB
    _persist_recommendations(student_id, recs[:10])

    logger.info(
        f"Generated {len(recs)} recommendations for student {student_id}"
    )
    return recs[:10]


# ─── Persist to DB ────────────────────────────────────────

def _persist_recommendations(student_id: str,
                               recs: List[Dict]) -> None:
    """Save top recommendations to the database."""
    for rec in recs:
        db.save_recommendation(
            student_id = student_id,
            topic      = rec["topic"],
            reason     = rec["reason"],
            priority   = rec["priority"],
            rec_type   = rec["rec_type"],
        )


# ─── Learning Path Builder ────────────────────────────────

def build_learning_path(student_id: str,
                         available_topics: List[str]) -> List[Dict]:
    """
    Build a sequential learning path for a student based on:
    - Knowledge gaps (highest priority)
    - Topics not yet studied
    - Advancement opportunities

    Args:
        student_id        — Student UUID
        available_topics  — All topics available in the document

    Returns ordered list of steps with estimated time.
    """
    progress      = db.get_topic_progress(student_id)
    gaps          = db.get_knowledge_gaps(student_id)
    studied_topics = {p["topic"] for p in progress}
    gap_topics    = {g["topic"] for g in gaps}

    path_steps = []

    # Step 1: Critical gaps first
    critical_gaps = sorted(
        [g for g in gaps if g["gap_score"] >= 0.5],
        key=lambda x: x["gap_score"],
        reverse=True,
    )
    for gap in critical_gaps:
        path_steps.append({
            "order":       len(path_steps) + 1,
            "topic":       gap["topic"],
            "type":        "gap_review",
            "priority":    "high",
            "est_minutes": 20,
            "why":         f"Detected knowledge gap (gap score: {gap['gap_score']:.0%})",
        })

    # Step 2: Unstudied topics from document
    for topic in available_topics:
        if topic not in studied_topics and topic not in gap_topics:
            if len(path_steps) < 10:
                path_steps.append({
                    "order":       len(path_steps) + 1,
                    "topic":       topic,
                    "type":        "new_topic",
                    "priority":    "medium",
                    "est_minutes": 30,
                    "why":         "Not yet studied — new material",
                })

    # Step 3: Weak topics needing reinforcement
    weak = [p for p in progress if p["mastery_score"] < 60
            and p["topic"] not in gap_topics]
    for tp in weak[:3]:
        path_steps.append({
            "order":       len(path_steps) + 1,
            "topic":       tp["topic"],
            "type":        "reinforcement",
            "priority":    "medium",
            "est_minutes": 15,
            "why":         f"Mastery at {tp['mastery_score']:.0f}% — needs practice",
        })

    return path_steps


# ─── Study Schedule Generator ────────────────────────────

def suggest_study_schedule(recs: List[Dict],
                             available_hours: float = 2.0) -> List[Dict]:
    """
    Map recommendations to a time-boxed daily study schedule.

    Args:
        recs             — Sorted recommendation list
        available_hours  — Hours available per session

    Returns a schedule list: [{topic, duration_mins, type, action}]
    """
    schedule = []
    remaining_mins = available_hours * 60

    time_per_type = {
        REC_GAP_FILL:      25,   # 25 min focused gap session
        REC_REINFORCEMENT: 20,   # 20 min reinforcement
        REC_REVIEW:        10,   # 10 min quick review
        REC_ADVANCEMENT:   30,   # 30 min advanced exploration
    }

    for rec in recs:
        dur = time_per_type.get(rec["rec_type"], 20)
        if remaining_mins < dur:
            break
        schedule.append({
            "topic":        rec["topic"],
            "duration_mins": dur,
            "type":          rec["rec_type"],
            "action":        rec.get("action", ""),
        })
        remaining_mins -= dur

    return schedule
