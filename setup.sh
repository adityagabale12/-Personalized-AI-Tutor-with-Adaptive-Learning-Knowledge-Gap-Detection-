#!/usr/bin/env bash
# ============================================================
# setup.sh  —  One-shot environment bootstrap for AI Tutor
# Usage:  bash setup.sh
# ============================================================

set -e

PYTHON=python3

echo ""
echo "=================================================="
echo "  AI Tutor — Setup Script"
echo "=================================================="
echo ""

# ── 1. Check Python version ────────────────────────────────
PY_VER=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python version: $PY_VER"
if [[ "$PY_VER" < "3.10" ]]; then
    echo "ERROR: Python 3.10+ required. Got $PY_VER"
    exit 1
fi

# ── 2. Create virtual environment ─────────────────────────
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    $PYTHON -m venv .venv
fi

source .venv/bin/activate
echo "Virtual environment activated."

# ── 3. Upgrade pip ────────────────────────────────────────
pip install --upgrade pip -q

# ── 4. Install requirements ────────────────────────────────
echo "Installing dependencies (this may take 5-10 minutes on first run)..."
pip install -r requirements.txt

# ── 5. Create data directories ────────────────────────────
mkdir -p data/pdfs data/indexes

# ── 6. Copy env template ──────────────────────────────────
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo ".env created from template."
fi

echo ""
echo "=================================================="
echo "  Setup complete!"
echo ""
echo "  To run the app:"
echo "    source .venv/bin/activate"
echo "    streamlit run app.py"
echo ""
echo "  Then open: http://localhost:8501"
echo "=================================================="
