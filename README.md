# 🎓 AI Tutor — Personalised Adaptive Learning System

A production-level AI tutoring platform with knowledge gap detection, adaptive quizzing, and personalised learning paths built with LangChain, FAISS, HuggingFace, Streamlit, and SQLite.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    STREAMLIT FRONTEND                    │
│  Home │ Upload │ Q&A │ Gaps │ Progress │ Quiz │ History  │
└────────────────────────┬────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌──────────────┐  ┌─────────────┐  ┌──────────────────┐
│  RAG Pipeline│  │  QA Engine  │  │  Quiz Generator  │
│  (LangChain) │  │  (flan-t5)  │  │  (LLM + MCQ)     │
│  FAISS Index │  │             │  │                  │
│  HF Embeddings│  └─────────────┘  └──────────────────┘
└──────┬───────┘          │                  │
       │                  ▼                  ▼
       │         ┌────────────────────────────────┐
       │         │       Gap Detector             │
       │         │  + Recommender Engine          │
       │         └───────────────┬────────────────┘
       │                         │
       ▼                         ▼
┌─────────────────────────────────────────────────────────┐
│                    SQLite Database                       │
│  students │ documents │ sessions │ interactions         │
│  quiz_attempts │ knowledge_gaps │ topic_progress        │
│  recommendations                                        │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Folder Structure

```
ai_tutor/
├── app.py                        # Streamlit application (main entry)
├── requirements.txt
├── README.md
│
├── core/                         # Business logic
│   ├── __init__.py
│   ├── rag_pipeline.py           # PDF ingestion, FAISS indexing, retrieval
│   ├── qa_engine.py              # RAG-based Q&A generation
│   ├── quiz_generator.py         # Adaptive MCQ generation
│   ├── gap_detector.py           # Knowledge gap analysis
│   └── recommender.py            # Personalised recommendation engine
│
├── database/
│   ├── __init__.py
│   └── db_manager.py             # SQLite schema + all CRUD operations
│
├── utils/
│   ├── __init__.py
│   ├── pdf_processor.py          # PDF validation, saving, ingestion
│   └── student_profiler.py       # Analytics, profiling, DataFrames
│
└── data/                         # Runtime data (git-ignored)
    ├── ai_tutor.db               # SQLite database
    ├── pdfs/                     # Uploaded PDF files
    └── indexes/                  # FAISS vector indexes
        └── <doc_id>/             # One folder per document
            ├── index.faiss
            └── index.pkl
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10 or 3.11
- 4 GB RAM minimum (8 GB recommended for the LLM)
- Internet connection (first run downloads models ~500 MB)

### 1. Clone / Copy the project
```bash
cd ai_tutor
```

### 2. Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ On Apple Silicon (M1/M2) replace `faiss-cpu` with `faiss-cpu==1.7.4` if needed.

### 4. Run the application
```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🚀 Quick Start Guide

1. **Log in** — Enter your name and email in the sidebar
2. **Upload a PDF** — Go to "Upload PDF" and upload your course material
3. **Ask questions** — Select "Ask & Learn", choose the document, start chatting
4. **Take a quiz** — Go to "Take Quiz", pick a topic and difficulty
5. **Review gaps** — Visit "Knowledge Gaps" to see where you need improvement
6. **Follow your path** — Check "Learning Path" for personalised study recommendations

---

## 🧠 How It Works

### RAG Pipeline (`core/rag_pipeline.py`)
1. PDF is loaded with LangChain's `PyPDFLoader`
2. Text is chunked with `RecursiveCharacterTextSplitter` (512 tokens, 64 overlap)
3. Each chunk is embedded with HuggingFace `all-MiniLM-L6-v2` (384-dim vectors)
4. Embeddings are stored in a FAISS index (L2 similarity search)
5. At query time, top-K most similar chunks are retrieved

### Answer Generation (`core/qa_engine.py`)
1. Retrieved chunks form the context window
2. A level-adapted prompt is constructed (beginner/intermediate/advanced)
3. `google/flan-t5-base` generates a grounded answer
4. Confidence score = inverse of mean retrieval distance

### Knowledge Gap Detection (`core/gap_detector.py`)
- **Quiz-based**: Wrong answers on a topic → gap score = 1 - accuracy
- **Interaction-based**: Low confidence answers + high question frequency → gap score
- Scores are stored and exponentially smoothed over time
- Severity: Critical (≥75%) / High (≥50%) / Medium (≥30%) / Low (<30%)

### Adaptive Difficulty (`core/gap_detector.py`)
- `calculate_adaptive_level()` weighs recent quiz scores (60%) + topic mastery (40%)
- Level updates after each quiz: Beginner → Intermediate → Advanced
- Quiz generator uses student level to select Bloom's taxonomy level

### Recommendation Engine (`core/recommender.py`)
Priority order:
1. **Gap-fill** — Critical knowledge gaps first
2. **Reinforcement** — Declining trend topics
3. **Spaced Repetition** — Topics not studied in 7+ days
4. **Advancement** — Topics with ≥85% mastery

---

## 🗄️ Database Schema

| Table | Purpose |
|-------|---------|
| `students` | Profile, level, stats |
| `documents` | Uploaded PDFs + index paths |
| `sessions` | Study session tracking |
| `interactions` | Q&A log with topics & confidence |
| `quiz_attempts` | Full quiz records with scores |
| `knowledge_gaps` | Gap scores per topic, updated over time |
| `topic_progress` | Rolling mastery score per topic |
| `recommendations` | Generated personalised recommendations |

---

## 🔧 Configuration

Key constants you can tune:

| File | Constant | Default | Description |
|------|----------|---------|-------------|
| `rag_pipeline.py` | `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace model |
| `rag_pipeline.py` | `CHUNK_SIZE` | `512` | Tokens per chunk |
| `rag_pipeline.py` | `TOP_K_RETRIEVAL` | `5` | Chunks retrieved per query |
| `gap_detector.py` | `GAP_THRESHOLD_MASTERY` | `60.0` | Min mastery % before flagging |
| `quiz_generator.py` | `DIFFICULTY_CONFIG` | — | Questions per difficulty level |

---

## 🔌 Swapping the LLM

The system uses `google/flan-t5-base` by default (runs on CPU, no GPU needed).

To use OpenAI GPT-4:
```python
# In core/qa_engine.py, replace _generate_answer():
from openai import OpenAI
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": prompt}]
)
answer = response.choices[0].message.content
```

---

## 📈 Production Checklist

- [ ] Replace `flan-t5-base` with a stronger LLM (GPT-4, Claude, Llama)
- [ ] Add authentication (OAuth / JWT)
- [ ] Migrate SQLite → PostgreSQL for multi-user scale
- [ ] Store FAISS indexes in cloud storage (S3 / GCS)
- [ ] Add rate limiting on the Streamlit API
- [ ] Enable HTTPS with a reverse proxy (nginx)
- [ ] Set up model caching with Redis
- [ ] Add monitoring (Prometheus + Grafana)
- [ ] Containerise with Docker

---

## 📄 License

MIT License — free for personal and commercial use.
