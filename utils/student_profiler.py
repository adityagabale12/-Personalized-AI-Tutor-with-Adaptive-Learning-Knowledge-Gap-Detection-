"""
============================================================
utils/student_profiler.py
Student Profiling & Analytics Utilities

Builds comprehensive student profiles and analytics summaries
used by the Streamlit dashboard.
============================================================
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
from loguru import logger

import database.db_manager as db
from core.gap_detector import calculate_adaptive_level, get_gap_summary
from core.recommender import generate_recommendations


# ─── Profile Builder ──────────────────────────────────────

def build_student_profile(student_id: str) -> Dict:
    """
    Assemble a full student profile including:
    - Base info (name, level, stats)
    - Knowledge gaps summary
    - Topic progress
    - Recent recommendations
    - Performance trends
    """
    student = db.get_student(student_id)
    if not student:
        return {}

    analytics = db.get_student_analytics(student_id)
    gaps      = get_gap_summary(student_id)
    recs      = generate_recommendations(student_id)

    # Refresh adaptive level
    level = calculate_adaptive_level(student_id)

    return {
        "student":         student,
        "level":           level,
        "analytics":       analytics,
        "gaps":            gaps,
        "recommendations": recs,
    }


# ─── Performance Trend DataFrame ─────────────────────────

def get_performance_dataframe(student_id: str) -> pd.DataFrame:
    """
    Return a pandas DataFrame of quiz history for chart rendering.
    Columns: attempted_at, topic, difficulty, score
    """
    history = db.get_quiz_history(student_id)
    if not history:
        return pd.DataFrame(columns=["Date", "Topic", "Difficulty", "Score"])

    rows = []
    for q in history:
        rows.append({
            "Date":       q["attempted_at"][:10],
            "Topic":      q["topic"],
            "Difficulty": q["difficulty"],
            "Score":      q["score"] or 0,
        })
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date")


def get_topic_mastery_dataframe(student_id: str) -> pd.DataFrame:
    """Topic mastery DataFrame for the radar / bar chart."""
    progress = db.get_topic_progress(student_id)
    if not progress:
        return pd.DataFrame(columns=["Topic", "Mastery", "Attempts", "Trend"])

    return pd.DataFrame([{
        "Topic":    p["topic"],
        "Mastery":  round(p["mastery_score"], 1),
        "Attempts": p["attempts"],
        "Trend":    p["trend"],
    } for p in progress])


def get_gap_dataframe(student_id: str) -> pd.DataFrame:
    """Knowledge gaps DataFrame for the heatmap / bar chart."""
    gaps = db.get_knowledge_gaps(student_id)
    if not gaps:
        return pd.DataFrame(columns=["Topic", "Gap Score", "Status"])

    return pd.DataFrame([{
        "Topic":     g["topic"],
        "Gap Score": round(g["gap_score"] * 100, 1),
        "Status":    g["status"],
        "Severity":  _gap_severity(g["gap_score"]),
    } for g in gaps])


# ─── Summary Statistics ───────────────────────────────────

def compute_summary_stats(student_id: str) -> Dict:
    """
    Fast summary KPIs for the top of the dashboard.
    """
    analytics = db.get_student_analytics(student_id)
    quiz_data = analytics.get("quizzes", {})
    sess_data = analytics.get("sessions", {})

    avg_score    = quiz_data.get("avg_score") or 0
    total_quizzes = quiz_data.get("total") or 0
    total_time   = sess_data.get("total_time") or 0
    total_sessions = sess_data.get("count") or 0
    gaps_count   = len(db.get_knowledge_gaps(student_id))

    student = db.get_student(student_id)
    level   = student.get("current_level", "beginner") if student else "beginner"

    return {
        "avg_score":       round(avg_score, 1),
        "total_quizzes":   total_quizzes,
        "total_time_hrs":  round((total_time or 0) / 60, 1),
        "total_sessions":  total_sessions,
        "active_gaps":     gaps_count,
        "current_level":   level.capitalize(),
    }


# ─── Learning Style Detector ──────────────────────────────

def detect_learning_style(student_id: str) -> str:
    """
    Simple heuristic to classify learning style based on usage.
    - High Q&A interaction, low quiz → Inquisitive / textual
    - High quiz, low interaction     → Practice-oriented
    - Balanced                        → Balanced

    Returns: 'inquisitive' | 'practice-oriented' | 'balanced'
    """
    student    = db.get_student(student_id)
    if not student:
        return "balanced"
    total_q    = student.get("total_questions", 0)
    total_sess = student.get("total_sessions", 0)
    quiz_hist  = db.get_quiz_history(student_id)
    quiz_count = len(quiz_hist)

    if quiz_count == 0 and total_q > 5:
        return "inquisitive"
    if quiz_count > total_q:
        return "practice-oriented"
    return "balanced"


# ─── Helpers ──────────────────────────────────────────────

def _gap_severity(gap_score: float) -> str:
    if gap_score >= 0.75:
        return "Critical"
    elif gap_score >= 0.5:
        return "High"
    elif gap_score >= 0.3:
        return "Medium"
    return "Low"


def get_all_students_summary() -> pd.DataFrame:
    """
    Admin overview: all students with key metrics.
    """
    students = db.get_all_students()
    if not students:
        return pd.DataFrame()

    rows = []
    for s in students:
        rows.append({
            "Name":          s["name"],
            "Email":         s["email"],
            "Level":         s["current_level"].capitalize(),
            "Sessions":      s["total_sessions"],
            "Questions":     s["total_questions"],
            "Avg Score (%)": round(s["avg_score"] or 0, 1),
            "Last Active":   (s["last_active"] or "")[:10],
        })
    return pd.DataFrame(rows)
