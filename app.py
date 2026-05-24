"""
============================================================
app.py  —  AI Tutor Streamlit Application
Personalised Adaptive Learning & Knowledge Gap Detection
============================================================
Run:  streamlit run app.py
============================================================
"""
import os
os.environ["USE_TF"] = "0"
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_option_menu import option_menu

# ── Bootstrap: ensure project root is on PYTHONPATH ───────
sys.path.insert(0, str(Path(__file__).parent))

# ── Lazy imports (keep startup fast) ───────────────────────
import database.db_manager as db
from utils.pdf_processor   import ingest_pdf
from utils.student_profiler import (
    build_student_profile,
    get_performance_dataframe,
    get_topic_mastery_dataframe,
    get_gap_dataframe,
    compute_summary_stats,
)
from core.recommender import generate_recommendations, build_learning_path


# ─── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title = "AI Tutor — Adaptive Learning",
    page_icon  = "🎓",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)


# ─── Global CSS ───────────────────────────────────────────
st.markdown("""
<style>
/* ── Typography & Base ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Metric Cards ── */
.metric-card {
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
    border-radius: 12px;
    padding: 20px 24px;
    color: white;
    text-align: center;
    box-shadow: 0 4px 15px rgba(37, 99, 235, 0.3);
}
.metric-card .value { font-size: 2rem; font-weight: 700; }
.metric-card .label { font-size: 0.85rem; opacity: 0.85; margin-top: 4px; }

/* ── Gap Severity Badges ── */
.badge-critical { background:#dc2626; color:white; padding:3px 10px; border-radius:20px; font-size:0.78rem; }
.badge-high     { background:#ea580c; color:white; padding:3px 10px; border-radius:20px; font-size:0.78rem; }
.badge-medium   { background:#ca8a04; color:white; padding:3px 10px; border-radius:20px; font-size:0.78rem; }
.badge-low      { background:#16a34a; color:white; padding:3px 10px; border-radius:20px; font-size:0.78rem; }

/* ── Recommendation Cards ── */
.rec-card {
    border-left: 4px solid #2563eb;
    background: #eff6ff;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.rec-card.gap-fill      { border-color: #dc2626; background: #fef2f2; }
.rec-card.reinforcement { border-color: #ea580c; background: #fff7ed; }
.rec-card.review        { border-color: #2563eb; background: #eff6ff; }
.rec-card.advancement   { border-color: #16a34a; background: #f0fdf4; }

/* ── Answer Box ── */
.answer-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 18px 22px;
    line-height: 1.7;
    margin-top: 10px;
}
.source-tag {
    display: inline-block;
    background: #dbeafe;
    color: #1d4ed8;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.78rem;
    margin: 2px;
}

/* ── Quiz ── */
.quiz-progress { height: 8px; border-radius: 4px; background: #e2e8f0; }
.quiz-progress-fill { height: 8px; border-radius: 4px; background: #2563eb; }
.correct-answer   { background: #d1fae5; border-radius: 6px; padding: 8px 12px; }
.incorrect-answer { background: #fee2e2; border-radius: 6px; padding: 8px 12px; }
</style>
""", unsafe_allow_html=True)


# ─── DB Init (once per process) ───────────────────────────
@st.cache_resource
def init_db():
    db.initialize_database()
    return True

init_db()


# ─── Session State Defaults ───────────────────────────────
def init_session():
    defaults = {
        "student_id":    None,
        "student_name":  None,
        "session_id":    None,
        "active_doc_id": None,
        "active_vs":     None,   # FAISS vectorstore object
        "chat_history":  [],
        "quiz_state":    None,
        "page":          "home",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🎓 AI Tutor")
        st.markdown("---")

        # ── Student Login / Register ──────────────────────
        if not st.session_state.student_id:
            st.markdown("### 👤 Student Login")
            with st.form("login_form"):
                name  = st.text_input("Your Name")
                email = st.text_input("Email Address")
                submitted = st.form_submit_button("Start Learning →", use_container_width=True)
                if submitted and name and email:
                    sid = db.create_student(name.strip(), email.strip())
                    st.session_state.student_id   = sid
                    st.session_state.student_name = name.strip()
                    sess = db.start_session(sid)
                    st.session_state.session_id   = sess
                    db.update_student_activity(sid)
                    st.rerun()
        else:
            student = db.get_student(st.session_state.student_id)
            level   = student.get("current_level", "beginner").capitalize() if student else "Beginner"
            st.markdown(f"**👤 {st.session_state.student_name}**")
            st.markdown(f"Level: `{level}`")
            if st.button("🔓 Logout", use_container_width=True):
                if st.session_state.session_id:
                    db.end_session(st.session_state.session_id)
                for k in list(st.session_state.keys()):
                    del st.session_state[k]
                st.rerun()

        st.markdown("---")

        # ── Navigation ────────────────────────────────────
        selected = option_menu(
            menu_title = None,
            options    = [
                "🏠 Home",
                "📄 Upload PDF",
                "💬 Ask & Learn",
                "🧠 Knowledge Gaps",
                "📊 My Progress",
                "📝 Take Quiz",
                "🗺️ Learning Path",
                "📚 History",
            ],
            icons      = ["house", "file-pdf", "chat-dots",
                          "exclamation-triangle", "bar-chart",
                          "pencil-square", "map", "clock-history"],
            menu_icon  = "cast",
            default_index = 0,
            styles     = {
                "container":  {"padding": "0"},
                "nav-link":   {"font-size": "0.88rem", "padding": "8px 12px"},
                "nav-link-selected": {"background-color": "#2563eb"},
            },
        )

        # ── Active Document Picker ─────────────────────────
        st.markdown("---")
        docs = db.get_all_documents()
        if docs:
            st.markdown("**📖 Active Document**")
            doc_names = {d["doc_id"]: d["filename"] for d in docs}
            chosen = st.selectbox(
                "Select document",
                options   = list(doc_names.keys()),
                format_func = lambda k: doc_names[k],
                label_visibility = "collapsed",
            )
            if chosen != st.session_state.active_doc_id:
                st.session_state.active_doc_id = chosen
                st.session_state.active_vs     = _load_vectorstore(chosen)

    return selected


def _load_vectorstore(doc_id: str):
    """Load FAISS index for the selected document."""
    doc = db.get_document(doc_id)
    if doc and doc.get("index_path"):
        from core.rag_pipeline import load_faiss_index
        return load_faiss_index(doc["index_path"], doc_id)
    return None


# ════════════════════════════════════════════════════════════
#  PAGE: HOME
# ════════════════════════════════════════════════════════════

def page_home():
    st.markdown("## 🏠 Welcome to Your AI Tutor")

    if not st.session_state.student_id:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info("👈 **Log in on the left** to start your personalised learning journey.")
        with col2:
            st.markdown("""
            **Features:**
            - 📄 Upload course PDFs
            - 💬 Ask questions naturally
            - 🧠 Detect knowledge gaps
            - 📊 Track your progress
            - 📝 Adaptive quizzes
            """)
        return

    sid   = st.session_state.student_id
    stats = compute_summary_stats(sid)

    st.markdown(f"### 👋 Hello, {st.session_state.student_name}!")

    # ── KPI Cards ─────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, stats["avg_score"],       "Avg Quiz Score (%)", "📊"),
        (c2, stats["total_quizzes"],    "Quizzes Taken",      "📝"),
        (c3, stats["total_time_hrs"],   "Hours Studied",      "⏱️"),
        (c4, stats["total_sessions"],   "Sessions",           "📅"),
        (c5, stats["active_gaps"],      "Active Gaps",        "🔍"),
        (c6, stats["current_level"],    "Current Level",      "🎯"),
    ]
    for col, val, label, icon in kpis:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:1.5rem">{icon}</div>
                <div class="value">{val}</div>
                <div class="label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Quick Recommendations ─────────────────────────────
    recs = generate_recommendations(sid)
    if recs:
        st.markdown("### 🎯 Today's Recommendations")
        for rec in recs[:3]:
            type_class = rec["rec_type"].replace("_", "-")
            st.markdown(f"""
            <div class="rec-card {type_class}">
                <strong>{rec['topic']}</strong><br>
                <small>{rec['reason']}</small><br>
                <small>💡 {rec.get('action', '')}</small>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  PAGE: UPLOAD PDF
# ════════════════════════════════════════════════════════════

def page_upload():
    st.markdown("## 📄 Upload Course Material")
    st.markdown("Upload your PDF textbooks or notes to enable Q&A and quiz generation.")

    with st.form("upload_form"):
        uploaded = st.file_uploader(
            "Choose a PDF file", type=["pdf"],
            help="Maximum 50 MB"
        )
        subject  = st.text_input("Subject / Course name (optional)",
                                  placeholder="e.g. Machine Learning, World History")
        submit   = st.form_submit_button("📥 Process & Index", use_container_width=True)

        if submit and uploaded:
            with st.spinner(f"Processing **{uploaded.name}**… This may take a minute."):
                result = ingest_pdf(
                    file_bytes = uploaded.read(),
                    filename   = uploaded.name,
                    subject    = subject,
                )

            if result["success"]:
                st.success(f"✅ **{uploaded.name}** indexed successfully!")
                col1, col2, col3 = st.columns(3)
                col1.metric("Pages", result["page_count"])
                col2.metric("Chunks", result["chunk_count"])
                col3.metric("Topics Found", len(result["topics"]))
                if result["topics"]:
                    st.markdown("**Detected Topics:**")
                    st.write(", ".join(result["topics"]))
            else:
                st.error(f"❌ Upload failed: {result['error']}")

    # ── Existing Documents ────────────────────────────────
    st.markdown("---")
    st.markdown("### 📚 Indexed Documents")
    docs = db.get_all_documents()
    if docs:
        for doc in docs:
            with st.expander(f"📄 {doc['filename']}  —  {doc['subject']}"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Pages",  doc["page_count"])
                c2.metric("Chunks", doc["chunk_count"])
                c3.metric("Status", doc["status"].capitalize())
                topics = json.loads(doc.get("topics") or "[]")
                if topics:
                    st.write("**Topics:** " + ", ".join(topics[:10]))
    else:
        st.info("No documents uploaded yet.")


# ════════════════════════════════════════════════════════════
#  PAGE: ASK & LEARN (Q&A)
# ════════════════════════════════════════════════════════════

def page_qa():
    st.markdown("## 💬 Ask & Learn")

    if not st.session_state.student_id:
        st.warning("Please log in first.")
        return

    if not st.session_state.active_vs:
        st.info("👈 **Select an active document** from the sidebar, or upload one first.")
        return

    doc  = db.get_document(st.session_state.active_doc_id)
    sid  = st.session_state.student_id
    sess = st.session_state.session_id

    st.markdown(f"**Active Document:** `{doc['filename']}`  |  "
                f"**Topics:** {', '.join(json.loads(doc.get('topics') or '[]')[:5])}")
    st.markdown("---")

    # ── Chat History ──────────────────────────────────────
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                for s in msg["sources"]:
                    st.markdown(f'<span class="source-tag">📄 {s}</span>',
                                unsafe_allow_html=True)

    # ── Question Input ────────────────────────────────────
    question = st.chat_input("Ask anything about the document…")
    if question:
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        # ── RAG Pipeline ──────────────────────────────────
        with st.chat_message("assistant"):
            with st.spinner("Searching document…"):
                from core.qa_engine import answer_question
                student = db.get_student(sid)
                level   = student.get("current_level", "intermediate") if student else "intermediate"

                result = answer_question(
                    question     = question,
                    vectorstore  = st.session_state.active_vs,
                    student_level = level,
                )

            # ── Display answer ─────────────────────────────
            st.markdown(result["answer"])
            for s in result["sources"]:
                st.markdown(f'<span class="source-tag">📄 {s}</span>',
                            unsafe_allow_html=True)

            conf = result["confidence"]
            conf_color = "#16a34a" if conf > 0.7 else "#ca8a04" if conf > 0.4 else "#dc2626"
            st.markdown(
                f'<small style="color:{conf_color}">Confidence: {conf:.0%}</small>',
                unsafe_allow_html=True
            )

        # ── Log to DB ─────────────────────────────────────
        db.log_interaction(
            session_id = sess,
            student_id = sid,
            doc_id     = st.session_state.active_doc_id,
            question   = question,
            answer     = result["answer"],
            confidence = result["confidence"],
            topics     = result["topics"],
        )

        # ── Append to chat history ─────────────────────────
        st.session_state.chat_history.append({
            "role":    "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })

    # ── Clear Chat ────────────────────────────────────────
    if st.session_state.chat_history:
        if st.button("🗑️ Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()


# ════════════════════════════════════════════════════════════
#  PAGE: KNOWLEDGE GAPS
# ════════════════════════════════════════════════════════════

def page_gaps():
    st.markdown("## 🧠 Knowledge Gap Analysis")

    if not st.session_state.student_id:
        st.warning("Please log in first.")
        return

    sid = st.session_state.student_id
    from core.gap_detector import get_gap_summary, detect_gaps_from_interactions

    # Auto-detect from interaction history
    detect_gaps_from_interactions(sid)

    summary = get_gap_summary(sid)
    df_gaps = get_gap_dataframe(sid)

    # ── Summary row ───────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Active Gaps",  summary["total_gaps"])
    c2.metric("🔴 Critical",         len(summary["critical"]))
    c3.metric("🟠 High Priority",    len(summary["high"]))
    c4.metric("🟡 Medium Priority",  len(summary["medium"]))

    st.markdown("---")

    if df_gaps.empty:
        st.success("🎉 No significant knowledge gaps detected yet. Keep studying!")
        return

    # ── Gap Bar Chart ─────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### Gap Score by Topic")
        color_map = {
            "Critical": "#dc2626", "High": "#ea580c",
            "Medium": "#ca8a04",   "Low": "#16a34a"
        }
        fig = px.bar(
            df_gaps.sort_values("Gap Score", ascending=True),
            x           = "Gap Score",
            y           = "Topic",
            color       = "Severity",
            orientation = "h",
            color_discrete_map = color_map,
            labels      = {"Gap Score": "Gap Score (%)"},
            height      = max(300, len(df_gaps) * 40),
        )
        fig.update_layout(
            plot_bgcolor  = "rgba(0,0,0,0)",
            paper_bgcolor = "rgba(0,0,0,0)",
            yaxis_title   = None,
            showlegend    = True,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("### Severity Breakdown")
        severity_counts = df_gaps["Severity"].value_counts()
        fig2 = px.pie(
            names  = severity_counts.index,
            values = severity_counts.values,
            color  = severity_counts.index,
            color_discrete_map = color_map,
            hole   = 0.45,
        )
        fig2.update_layout(
            paper_bgcolor = "rgba(0,0,0,0)",
            showlegend    = True,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Gap Cards ─────────────────────────────────────────
    st.markdown("### Detailed Gap Report")
    for _, row in df_gaps.iterrows():
        sev_lower  = row["Severity"].lower()
        sev_html   = f'<span class="badge-{sev_lower}">{row["Severity"]}</span>'
        with st.expander(f"📌 {row['Topic']}  {row['Severity']} — Gap: {row['Gap Score']:.0f}%"):
            st.markdown(f"**Status:** {row['Status'].capitalize()}")
            st.markdown(f"**Gap Score:** {row['Gap Score']:.0f}% (higher = bigger gap)")
            st.progress(int(row["Gap Score"]))
            st.markdown("**💡 Suggestion:** Review this topic in your course material "
                        "and take a focused practice quiz.")


# ════════════════════════════════════════════════════════════
#  PAGE: PROGRESS DASHBOARD
# ════════════════════════════════════════════════════════════

def page_progress():
    st.markdown("## 📊 My Learning Progress")

    if not st.session_state.student_id:
        st.warning("Please log in first.")
        return

    sid  = st.session_state.student_id
    df_quiz  = get_performance_dataframe(sid)
    df_topic = get_topic_mastery_dataframe(sid)
    stats    = compute_summary_stats(sid)

    # ── KPIs ──────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average Score",   f"{stats['avg_score']}%")
    c2.metric("Quizzes Taken",   stats["total_quizzes"])
    c3.metric("Hours Studied",   stats["total_time_hrs"])
    c4.metric("Current Level",   stats["current_level"])

    st.markdown("---")

    if df_quiz.empty:
        st.info("Take some quizzes to see your progress charts!")
        return

    col_l, col_r = st.columns(2)

    # ── Score Over Time ───────────────────────────────────
    with col_l:
        st.markdown("### Quiz Score Trend")
        fig = px.line(
            df_quiz, x="Date", y="Score",
            color     = "Difficulty",
            markers   = True,
            title     = "Score Over Time by Difficulty",
            color_discrete_map = {
                "easy": "#16a34a", "medium": "#ca8a04", "hard": "#dc2626"
            },
        )
        fig.update_layout(
            plot_bgcolor  = "rgba(0,0,0,0)",
            paper_bgcolor = "rgba(0,0,0,0)",
            yaxis_range   = [0, 105],
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Topic Mastery ─────────────────────────────────────
    with col_r:
        if not df_topic.empty:
            st.markdown("### Topic Mastery")
            trend_colors = {
                "improving": "#16a34a",
                "declining": "#dc2626",
                "neutral":   "#2563eb",
            }
            df_topic["Color"] = df_topic["Trend"].map(trend_colors)
            fig2 = px.bar(
                df_topic.sort_values("Mastery"),
                x           = "Mastery",
                y           = "Topic",
                orientation = "h",
                color       = "Trend",
                color_discrete_map = {
                    "improving": "#16a34a",
                    "declining": "#dc2626",
                    "neutral":   "#64748b",
                },
                title = "Mastery % per Topic",
            )
            fig2.update_layout(
                plot_bgcolor  = "rgba(0,0,0,0)",
                paper_bgcolor = "rgba(0,0,0,0)",
                xaxis_range   = [0, 105],
                yaxis_title   = None,
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Score Distribution ────────────────────────────────
    st.markdown("### Score Distribution by Topic")
    if not df_quiz.empty:
        fig3 = px.box(
            df_quiz, x="Topic", y="Score", color="Difficulty",
            color_discrete_map={
                "easy": "#16a34a", "medium": "#ca8a04", "hard": "#dc2626"
            },
        )
        fig3.update_layout(
            plot_bgcolor  = "rgba(0,0,0,0)",
            paper_bgcolor = "rgba(0,0,0,0)",
        )
        st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════
#  PAGE: QUIZ
# ════════════════════════════════════════════════════════════

def page_quiz():
    st.markdown("## 📝 Adaptive Quiz")

    if not st.session_state.student_id:
        st.warning("Please log in first.")
        return

    if not st.session_state.active_vs:
        st.info("👈 Please select a document from the sidebar first.")
        return

    sid    = st.session_state.student_id
    sess   = st.session_state.session_id
    doc_id = st.session_state.active_doc_id
    doc    = db.get_document(doc_id)
    topics = json.loads(doc.get("topics") or "[]") if doc else []
    student = db.get_student(sid)
    level   = student.get("current_level", "intermediate") if student else "intermediate"

    qs = st.session_state.quiz_state

    # ── Quiz Setup Screen ─────────────────────────────────
    if qs is None:
        st.markdown(f"**Document:** `{doc['filename'] if doc else 'N/A'}`  |  "
                    f"**Your Level:** `{level.capitalize()}`")

        with st.form("quiz_setup"):
            topic = st.selectbox(
                "Choose a topic",
                topics if topics else ["General"],
            )
            difficulty = st.select_slider(
                "Difficulty",
                options = ["easy", "medium", "hard"],
                value   = {"beginner": "easy", "intermediate": "medium",
                           "advanced": "hard"}.get(level, "medium"),
            )
            n_q = st.slider("Number of questions", 3, 10, 5)
            go  = st.form_submit_button("🚀 Generate Quiz", use_container_width=True)

            if go:
                with st.spinner("Generating adaptive quiz…"):
                    from core.quiz_generator import generate_quiz
                    questions = generate_quiz(
                        topic              = topic,
                        vectorstore        = st.session_state.active_vs,
                        student_level      = level,
                        difficulty_override = difficulty,
                        n_questions        = n_q,
                    )

                if not questions:
                    st.error("Could not generate questions. Try a different topic.")
                    return

                attempt_id = db.save_quiz_attempt(
                    student_id = sid,
                    session_id = sess,
                    doc_id     = doc_id,
                    topic      = topic,
                    difficulty = difficulty,
                    questions  = questions,
                )
                st.session_state.quiz_state = {
                    "attempt_id": attempt_id,
                    "questions":  questions,
                    "answers":    [None] * len(questions),
                    "current_q":  0,
                    "submitted":  False,
                    "start_time": time.time(),
                    "topic":      topic,
                    "difficulty": difficulty,
                }
                st.rerun()
        return

    # ── Quiz In Progress ──────────────────────────────────
    questions = qs["questions"]
    n_total   = len(questions)

    if not qs["submitted"]:
        # Progress bar
        current = qs["current_q"]
        st.markdown(
            f"**Question {current + 1} of {n_total}** — "
            f"Topic: `{qs['topic']}` | Difficulty: `{qs['difficulty'].capitalize()}`"
        )
        progress_pct = current / n_total
        st.progress(progress_pct)

        q = questions[current]
        st.markdown(f"### {q['text']}")

        # Radio options
        selected = st.radio(
            "Choose your answer:",
            q["options"],
            key    = f"q_{current}",
            index  = (q["options"].index(qs["answers"][current])
                      if qs["answers"][current] in q["options"] else 0),
        )
        qs["answers"][current] = selected

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            if current > 0 and st.button("⬅ Previous"):
                qs["current_q"] -= 1
                st.rerun()
        with col2:
            if current < n_total - 1:
                if st.button("Next ➡", use_container_width=True):
                    qs["current_q"] += 1
                    st.rerun()
            else:
                if st.button("✅ Submit Quiz", use_container_width=True, type="primary"):
                    qs["submitted"] = True
                    st.rerun()
        with col3:
            if st.button("🗑️ Abandon"):
                st.session_state.quiz_state = None
                st.rerun()

    # ── Quiz Results ──────────────────────────────────────
    else:
        from core.quiz_generator import score_quiz
        from core.gap_detector   import detect_gaps_from_quiz

        answers = [a or "" for a in qs["answers"]]
        results = score_quiz(questions, answers)
        time_taken = int(time.time() - qs["start_time"])

        # Persist to DB
        db.complete_quiz(
            attempt_id = qs["attempt_id"],
            answers    = answers,
            score      = results["score_pct"],
            time_secs  = time_taken,
        )

        # Detect gaps from this quiz
        detect_gaps_from_quiz(
            student_id     = sid,
            quiz_attempt   = qs,
            questions      = questions,
            student_answers = answers,
        )

        # ── Score Summary ─────────────────────────────────
        score  = results["score_pct"]
        colour = "#16a34a" if score >= 70 else "#ca8a04" if score >= 45 else "#dc2626"
        emoji  = "🏆" if score >= 85 else "✅" if score >= 70 else "📈" if score >= 45 else "📚"

        st.markdown(f"## {emoji} Quiz Complete!")
        c1, c2, c3 = st.columns(3)
        c1.metric("Your Score",     f"{score:.0f}%")
        c2.metric("Correct",        f"{results['n_correct']} / {results['n_total']}")
        c3.metric("Time",           f"{time_taken // 60}m {time_taken % 60}s")

        # Per-topic breakdown
        if results["topic_scores"]:
            st.markdown("**Performance by Topic:**")
            for t, s in results["topic_scores"].items():
                st.write(f"- `{t}`: {s:.0f}%")

        st.markdown("---")
        st.markdown("### 📋 Review Answers")
        for i, pq in enumerate(results["per_question"]):
            icon   = "✅" if pq["is_correct"] else "❌"
            colour_cls = "correct-answer" if pq["is_correct"] else "incorrect-answer"
            with st.expander(f"{icon} Q{i+1}: {pq['question'][:80]}…"):
                st.markdown(
                    f'<div class="{colour_cls}">Your answer: <strong>{pq["student_answer"]}</strong></div>',
                    unsafe_allow_html=True
                )
                if not pq["is_correct"]:
                    st.markdown(f"**Correct answer:** {pq['correct_answer']}")
                st.markdown(f"**Explanation:** {pq['explanation']}")

        # Next action buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Take Another Quiz", use_container_width=True):
                st.session_state.quiz_state = None
                st.rerun()
        with col2:
            if st.button("🧠 View Knowledge Gaps", use_container_width=True):
                st.session_state.quiz_state = None
                st.session_state.page = "gaps"
                st.rerun()


# ════════════════════════════════════════════════════════════
#  PAGE: LEARNING PATH
# ════════════════════════════════════════════════════════════

def page_learning_path():
    st.markdown("## 🗺️ Personalised Learning Path")

    if not st.session_state.student_id:
        st.warning("Please log in first.")
        return

    sid  = st.session_state.student_id
    recs = generate_recommendations(sid)

    doc_topics = []
    if st.session_state.active_doc_id:
        doc = db.get_document(st.session_state.active_doc_id)
        if doc:
            doc_topics = json.loads(doc.get("topics") or "[]")

    path = build_learning_path(sid, doc_topics)

    # ── Recommendations ───────────────────────────────────
    st.markdown("### 🎯 Recommended Focus Areas")
    if recs:
        for i, rec in enumerate(recs, 1):
            type_class = rec["rec_type"].replace("_", "-")
            icon_map   = {
                "gap_fill":      "🔴",
                "reinforcement": "🟠",
                "review":        "🔵",
                "advancement":   "🟢",
            }
            icon = icon_map.get(rec["rec_type"], "⚪")
            st.markdown(f"""
            <div class="rec-card {type_class}">
                <strong>{icon} #{i} — {rec['topic']}</strong><br>
                <small>{rec['reason']}</small><br>
                <small>💡 <em>{rec.get('action', '')}</em></small>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Complete some quizzes to generate personalised recommendations.")

    # ── Learning Path Steps ───────────────────────────────
    if path:
        st.markdown("---")
        st.markdown("### 📍 Suggested Study Sequence")
        total_mins = sum(s["est_minutes"] for s in path)
        st.markdown(f"*Estimated total time: **{total_mins} minutes***")

        for step in path:
            priority_color = {
                "high": "#fef2f2",
                "medium": "#fffbeb",
                "low": "#f0fdf4",
            }.get(step["priority"], "#f8fafc")

            st.markdown(f"""
            <div style="background:{priority_color};border-radius:8px;
                        padding:12px 16px;margin-bottom:8px;
                        border-left:4px solid #64748b;">
                <strong>Step {step['order']}: {step['topic']}</strong>
                &nbsp;&nbsp;<small>⏱ {step['est_minutes']} min</small><br>
                <small>{step['why']}</small>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  PAGE: HISTORY
# ════════════════════════════════════════════════════════════

def page_history():
    st.markdown("## 📚 Learning History")

    if not st.session_state.student_id:
        st.warning("Please log in first.")
        return

    sid = st.session_state.student_id

    tab1, tab2 = st.tabs(["💬 Q&A History", "📝 Quiz History"])

    with tab1:
        interactions = db.get_student_interactions(sid, limit=30)
        if not interactions:
            st.info("No Q&A history yet. Start asking questions!")
        else:
            for rec in interactions:
                topics = json.loads(rec.get("topics_covered") or "[]")
                conf   = rec.get("confidence") or 0
                with st.expander(
                    f"❓ {rec['question'][:80]}…  "
                    f"— {rec['timestamp'][:16]}"
                ):
                    st.markdown(f"**Question:** {rec['question']}")
                    st.markdown(f"**Answer:** {rec['answer'][:500]}…"
                                if len(rec["answer"]) > 500 else
                                f"**Answer:** {rec['answer']}")
                    st.markdown(
                        f"**Confidence:** {conf:.0%}  |  "
                        f"**Topics:** {', '.join(topics) or 'N/A'}"
                    )

    with tab2:
        quiz_hist = db.get_quiz_history(sid)
        if not quiz_hist:
            st.info("No quizzes completed yet.")
        else:
            for q in quiz_hist:
                score = q.get("score") or 0
                emoji = "🏆" if score >= 85 else "✅" if score >= 70 else "📈"
                with st.expander(
                    f"{emoji} {q['topic']}  [{q['difficulty'].capitalize()}]  "
                    f"— Score: {score:.0f}%  —  {q['attempted_at'][:16]}"
                ):
                    c1, c2 = st.columns(2)
                    c1.metric("Score",      f"{score:.0f}%")
                    c2.metric("Time Taken", f"{(q.get('time_taken_secs') or 0) // 60}m "
                                            f"{(q.get('time_taken_secs') or 0) % 60}s")
                    questions = json.loads(q.get("questions") or "[]")
                    answers   = json.loads(q.get("answers")   or "[]")
                    st.markdown(f"**{len(questions)} questions** attempted")


# ════════════════════════════════════════════════════════════
#  MAIN ROUTER
# ════════════════════════════════════════════════════════════

def main():
    selected = render_sidebar()

    page_map = {
        "🏠 Home":           page_home,
        "📄 Upload PDF":     page_upload,
        "💬 Ask & Learn":    page_qa,
        "🧠 Knowledge Gaps": page_gaps,
        "📊 My Progress":    page_progress,
        "📝 Take Quiz":      page_quiz,
        "🗺️ Learning Path":  page_learning_path,
        "📚 History":        page_history,
    }

    render_fn = page_map.get(selected, page_home)
    render_fn()


if __name__ == "__main__":
    main()
