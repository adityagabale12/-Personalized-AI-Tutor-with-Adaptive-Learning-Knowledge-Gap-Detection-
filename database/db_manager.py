"""
============================================================
database/db_manager.py
SQLite Database Manager for AI Tutor System
Handles: Students, Sessions, Quiz Results, Progress, Gaps
============================================================
"""

import sqlite3
import json
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
from loguru import logger


# ─── Database Path ────────────────────────────────────────
DB_PATH = Path("data/ai_tutor.db")


def get_connection() -> sqlite3.Connection:
    """Get a thread-safe SQLite connection with WAL mode for concurrency."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row          # Enables dict-like row access
    conn.execute("PRAGMA journal_mode=WAL")  # Better concurrent reads
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize_database() -> None:
    """
    Create all tables if they don't exist.
    Schema covers: students, documents, sessions, quiz attempts,
    knowledge gaps, topic progress, and learning recommendations.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # ── Students Table ─────────────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id      TEXT PRIMARY KEY,
            name            TEXT NOT NULL,
            email           TEXT UNIQUE NOT NULL,
            created_at      TEXT NOT NULL,
            last_active     TEXT,
            total_sessions  INTEGER DEFAULT 0,
            total_questions INTEGER DEFAULT 0,
            avg_score       REAL DEFAULT 0.0,
            current_level   TEXT DEFAULT 'beginner',  -- beginner / intermediate / advanced
            learning_style  TEXT DEFAULT 'balanced',  -- visual / textual / mixed / balanced
            metadata        TEXT DEFAULT '{}'         -- JSON blob for extra profile data
        )
    """)

    # ── Uploaded Documents Table ────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id          TEXT PRIMARY KEY,
            filename        TEXT NOT NULL,
            subject         TEXT,
            upload_date     TEXT NOT NULL,
            page_count      INTEGER,
            chunk_count     INTEGER,
            index_path      TEXT,           -- Path to FAISS index on disk
            topics          TEXT,           -- JSON list of extracted topics
            status          TEXT DEFAULT 'processing'  -- processing / ready / error
        )
    """)

    # ── Study Sessions Table ────────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id      TEXT PRIMARY KEY,
            student_id      TEXT NOT NULL,
            doc_id          TEXT,
            started_at      TEXT NOT NULL,
            ended_at        TEXT,
            duration_mins   REAL DEFAULT 0.0,
            questions_asked INTEGER DEFAULT 0,
            FOREIGN KEY (student_id) REFERENCES students(student_id),
            FOREIGN KEY (doc_id)     REFERENCES documents(doc_id)
        )
    """)

    # ── Q&A Interactions Table ──────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            interaction_id  TEXT PRIMARY KEY,
            session_id      TEXT NOT NULL,
            student_id      TEXT NOT NULL,
            doc_id          TEXT,
            question        TEXT NOT NULL,
            answer          TEXT NOT NULL,
            confidence      REAL,           -- Model confidence score 0-1
            topics_covered  TEXT,           -- JSON list of topics in this Q&A
            timestamp       TEXT NOT NULL,
            feedback        INTEGER,        -- 1 = helpful, 0 = not helpful, NULL = no feedback
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        )
    """)

    # ── Quiz Attempts Table ─────────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS quiz_attempts (
            attempt_id      TEXT PRIMARY KEY,
            student_id      TEXT NOT NULL,
            session_id      TEXT,
            doc_id          TEXT,
            topic           TEXT NOT NULL,
            difficulty      TEXT NOT NULL,  -- easy / medium / hard
            questions       TEXT NOT NULL,  -- JSON list of question objects
            answers         TEXT,           -- JSON list of student answers
            score           REAL,           -- 0-100
            time_taken_secs INTEGER,
            attempted_at    TEXT NOT NULL,
            completed       INTEGER DEFAULT 0,  -- 0 or 1
            FOREIGN KEY (student_id) REFERENCES students(student_id)
        )
    """)

    # ── Knowledge Gaps Table ───────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_gaps (
            gap_id          TEXT PRIMARY KEY,
            student_id      TEXT NOT NULL,
            topic           TEXT NOT NULL,
            subtopic        TEXT,
            gap_score       REAL NOT NULL,  -- 0 (no gap) to 1 (severe gap)
            evidence        TEXT,           -- JSON list of question IDs showing this gap
            detected_at     TEXT NOT NULL,
            resolved_at     TEXT,           -- NULL means still a gap
            status          TEXT DEFAULT 'active',  -- active / improving / resolved
            FOREIGN KEY (student_id) REFERENCES students(student_id)
        )
    """)

    # ── Topic Progress Table ────────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS topic_progress (
            progress_id     TEXT PRIMARY KEY,
            student_id      TEXT NOT NULL,
            topic           TEXT NOT NULL,
            mastery_score   REAL DEFAULT 0.0,   -- 0-100
            attempts        INTEGER DEFAULT 0,
            correct         INTEGER DEFAULT 0,
            last_studied    TEXT,
            trend           TEXT DEFAULT 'neutral',  -- improving / declining / neutral
            UNIQUE(student_id, topic),
            FOREIGN KEY (student_id) REFERENCES students(student_id)
        )
    """)

    # ── Learning Recommendations Table ─────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recommendations (
            rec_id          TEXT PRIMARY KEY,
            student_id      TEXT NOT NULL,
            topic           TEXT NOT NULL,
            reason          TEXT,           -- Why this is recommended
            priority        INTEGER DEFAULT 5,  -- 1 (highest) to 10 (lowest)
            rec_type        TEXT,           -- gap_fill / reinforcement / advancement
            created_at      TEXT NOT NULL,
            acted_on        INTEGER DEFAULT 0,
            FOREIGN KEY (student_id) REFERENCES students(student_id)
        )
    """)

    conn.commit()
    conn.close()
    logger.info("✅ Database initialized successfully.")


# ─── Student CRUD ──────────────────────────────────────────

def create_student(name: str, email: str) -> str:
    """Create a new student record. Returns student_id."""
    conn = get_connection()
    student_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    try:
        conn.execute("""
            INSERT INTO students (student_id, name, email, created_at, last_active)
            VALUES (?, ?, ?, ?, ?)
        """, (student_id, name, email, now, now))
        conn.commit()
        logger.info(f"Created student: {name} ({student_id})")
        return student_id
    except sqlite3.IntegrityError:
        # Email already exists — fetch existing student
        row = conn.execute(
            "SELECT student_id FROM students WHERE email = ?", (email,)
        ).fetchone()
        return row["student_id"]
    finally:
        conn.close()


def get_student(student_id: str) -> Optional[Dict]:
    """Fetch a student profile by ID."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM students WHERE student_id = ?", (student_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_student_by_email(email: str) -> Optional[Dict]:
    """Fetch a student profile by email."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM students WHERE email = ?", (email,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_students() -> List[Dict]:
    """Return all students."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM students ORDER BY last_active DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_student_activity(student_id: str) -> None:
    """Bump last_active and increment session count."""
    conn = get_connection()
    conn.execute("""
        UPDATE students
        SET last_active = ?, total_sessions = total_sessions + 1
        WHERE student_id = ?
    """, (datetime.utcnow().isoformat(), student_id))
    conn.commit()
    conn.close()


def update_student_level(student_id: str, level: str) -> None:
    """Update the student's adaptive difficulty level."""
    conn = get_connection()
    conn.execute(
        "UPDATE students SET current_level = ? WHERE student_id = ?",
        (level, student_id)
    )
    conn.commit()
    conn.close()


# ─── Document CRUD ─────────────────────────────────────────

def register_document(filename: str, subject: str, page_count: int,
                       chunk_count: int, index_path: str,
                       topics: List[str]) -> str:
    """Register an uploaded & indexed document. Returns doc_id."""
    conn = get_connection()
    doc_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT INTO documents
            (doc_id, filename, subject, upload_date, page_count,
             chunk_count, index_path, topics, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ready')
    """, (doc_id, filename, subject, now, page_count,
          chunk_count, index_path, json.dumps(topics)))
    conn.commit()
    conn.close()
    logger.info(f"Registered document: {filename} ({doc_id})")
    return doc_id


def get_document(doc_id: str) -> Optional[Dict]:
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_documents() -> List[Dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM documents WHERE status = 'ready' ORDER BY upload_date DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── Session Management ────────────────────────────────────

def start_session(student_id: str, doc_id: Optional[str] = None) -> str:
    """Open a new study session. Returns session_id."""
    conn = get_connection()
    session_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT INTO sessions (session_id, student_id, doc_id, started_at)
        VALUES (?, ?, ?, ?)
    """, (session_id, student_id, doc_id, now))
    conn.commit()
    conn.close()
    return session_id


def end_session(session_id: str) -> None:
    """Close a session, compute duration."""
    conn = get_connection()
    now = datetime.utcnow().isoformat()
    session = conn.execute(
        "SELECT started_at FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    if session:
        start = datetime.fromisoformat(session["started_at"])
        duration = (datetime.utcnow() - start).total_seconds() / 60
        conn.execute("""
            UPDATE sessions SET ended_at = ?, duration_mins = ?
            WHERE session_id = ?
        """, (now, round(duration, 2), session_id))
        conn.commit()
    conn.close()


# ─── Interactions ──────────────────────────────────────────

def log_interaction(session_id: str, student_id: str, doc_id: str,
                    question: str, answer: str, confidence: float,
                    topics: List[str]) -> str:
    """Save a Q&A interaction. Returns interaction_id."""
    conn = get_connection()
    interaction_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT INTO interactions
            (interaction_id, session_id, student_id, doc_id,
             question, answer, confidence, topics_covered, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (interaction_id, session_id, student_id, doc_id,
          question, answer, confidence, json.dumps(topics), now))
    # Increment total questions on student record
    conn.execute("""
        UPDATE students SET total_questions = total_questions + 1
        WHERE student_id = ?
    """, (student_id,))
    conn.commit()
    conn.close()
    return interaction_id


def get_student_interactions(student_id: str, limit: int = 50) -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM interactions WHERE student_id = ?
        ORDER BY timestamp DESC LIMIT ?
    """, (student_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── Quiz Attempts ─────────────────────────────────────────

def save_quiz_attempt(student_id: str, session_id: str, doc_id: str,
                      topic: str, difficulty: str,
                      questions: List[Dict]) -> str:
    """Persist a generated quiz before the student answers it."""
    conn = get_connection()
    attempt_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT INTO quiz_attempts
            (attempt_id, student_id, session_id, doc_id, topic,
             difficulty, questions, attempted_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (attempt_id, student_id, session_id, doc_id, topic,
          difficulty, json.dumps(questions), now))
    conn.commit()
    conn.close()
    return attempt_id


def complete_quiz(attempt_id: str, answers: List[str],
                  score: float, time_secs: int) -> None:
    """Record student answers and score for a quiz attempt."""
    conn = get_connection()
    conn.execute("""
        UPDATE quiz_attempts
        SET answers = ?, score = ?, time_taken_secs = ?, completed = 1
        WHERE attempt_id = ?
    """, (json.dumps(answers), score, time_secs, attempt_id))
    conn.commit()
    conn.close()


def get_quiz_history(student_id: str) -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM quiz_attempts WHERE student_id = ? AND completed = 1
        ORDER BY attempted_at DESC
    """, (student_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── Knowledge Gaps ────────────────────────────────────────

def upsert_knowledge_gap(student_id: str, topic: str,
                          subtopic: str, gap_score: float,
                          evidence_ids: List[str]) -> None:
    """
    Insert or update a knowledge gap record.
    gap_score: 0.0 (no gap) → 1.0 (severe gap)
    """
    conn = get_connection()
    now = datetime.utcnow().isoformat()
    existing = conn.execute("""
        SELECT gap_id, gap_score FROM knowledge_gaps
        WHERE student_id = ? AND topic = ? AND status != 'resolved'
    """, (student_id, topic)).fetchone()

    if existing:
        new_score = round((existing["gap_score"] * 0.6 + gap_score * 0.4), 4)
        status = "improving" if new_score < existing["gap_score"] else "active"
        conn.execute("""
            UPDATE knowledge_gaps
            SET gap_score = ?, evidence = ?, status = ?
            WHERE gap_id = ?
        """, (new_score, json.dumps(evidence_ids), status, existing["gap_id"]))
    else:
        gap_id = str(uuid.uuid4())
        conn.execute("""
            INSERT INTO knowledge_gaps
                (gap_id, student_id, topic, subtopic, gap_score,
                 evidence, detected_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active')
        """, (gap_id, student_id, topic, subtopic,
              gap_score, json.dumps(evidence_ids), now))

    conn.commit()
    conn.close()


def get_knowledge_gaps(student_id: str) -> List[Dict]:
    """Return all active knowledge gaps for a student."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM knowledge_gaps
        WHERE student_id = ? AND status != 'resolved'
        ORDER BY gap_score DESC
    """, (student_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── Topic Progress ────────────────────────────────────────

def upsert_topic_progress(student_id: str, topic: str,
                           correct: bool) -> None:
    """Update rolling topic mastery score after a quiz question."""
    conn = get_connection()
    existing = conn.execute("""
        SELECT * FROM topic_progress
        WHERE student_id = ? AND topic = ?
    """, (student_id, topic)).fetchone()

    now = datetime.utcnow().isoformat()
    if existing:
        attempts = existing["attempts"] + 1
        correct_count = existing["correct"] + (1 if correct else 0)
        mastery = round((correct_count / attempts) * 100, 2)
        old_mastery = existing["mastery_score"]
        trend = ("improving" if mastery > old_mastery
                 else "declining" if mastery < old_mastery
                 else "neutral")
        conn.execute("""
            UPDATE topic_progress
            SET mastery_score = ?, attempts = ?, correct = ?,
                last_studied = ?, trend = ?
            WHERE student_id = ? AND topic = ?
        """, (mastery, attempts, correct_count, now, trend,
              student_id, topic))
    else:
        mastery = 100.0 if correct else 0.0
        conn.execute("""
            INSERT INTO topic_progress
                (progress_id, student_id, topic, mastery_score,
                 attempts, correct, last_studied, trend)
            VALUES (?, ?, ?, ?, 1, ?, ?, 'neutral')
        """, (str(uuid.uuid4()), student_id, topic,
              mastery, 1 if correct else 0, now))

    conn.commit()
    conn.close()


def get_topic_progress(student_id: str) -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM topic_progress WHERE student_id = ?
        ORDER BY mastery_score ASC
    """, (student_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── Recommendations ──────────────────────────────────────

def save_recommendation(student_id: str, topic: str,
                         reason: str, priority: int,
                         rec_type: str) -> None:
    conn = get_connection()
    conn.execute("""
        INSERT INTO recommendations
            (rec_id, student_id, topic, reason, priority,
             rec_type, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (str(uuid.uuid4()), student_id, topic, reason,
          priority, rec_type, datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()


def get_recommendations(student_id: str) -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM recommendations
        WHERE student_id = ? AND acted_on = 0
        ORDER BY priority ASC
        LIMIT 10
    """, (student_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_student_analytics(student_id: str) -> Dict:
    """
    Aggregate analytics for the student dashboard.
    Returns sessions, quiz stats, top gaps, topic mastery.
    """
    conn = get_connection()

    # Session stats
    sessions = conn.execute("""
        SELECT COUNT(*) as count,
               SUM(duration_mins) as total_time,
               AVG(duration_mins) as avg_time
        FROM sessions WHERE student_id = ?
    """, (student_id,)).fetchone()

    # Quiz stats
    quizzes = conn.execute("""
        SELECT COUNT(*) as total,
               AVG(score) as avg_score,
               MAX(score) as best_score,
               MIN(score) as worst_score
        FROM quiz_attempts
        WHERE student_id = ? AND completed = 1
    """, (student_id,)).fetchone()

    # Recent quiz scores (for trend chart)
    recent_scores = conn.execute("""
        SELECT topic, difficulty, score, attempted_at
        FROM quiz_attempts
        WHERE student_id = ? AND completed = 1
        ORDER BY attempted_at DESC LIMIT 20
    """, (student_id,)).fetchall()

    # Top knowledge gaps
    gaps = conn.execute("""
        SELECT topic, gap_score, status
        FROM knowledge_gaps
        WHERE student_id = ? AND status != 'resolved'
        ORDER BY gap_score DESC LIMIT 5
    """, (student_id,)).fetchall()

    # Topic mastery
    topics = conn.execute("""
        SELECT topic, mastery_score, attempts, trend
        FROM topic_progress
        WHERE student_id = ?
        ORDER BY mastery_score DESC
    """, (student_id,)).fetchall()

    conn.close()
    return {
        "sessions":      dict(sessions) if sessions else {},
        "quizzes":       dict(quizzes)  if quizzes  else {},
        "recent_scores": [dict(r) for r in recent_scores],
        "gaps":          [dict(r) for r in gaps],
        "topics":        [dict(r) for r in topics],
    }
