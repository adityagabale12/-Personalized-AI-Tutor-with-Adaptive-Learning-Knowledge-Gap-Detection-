@echo off
REM ============================================================
REM setup.bat  —  Windows setup script for AI Tutor
REM Usage:  setup.bat
REM ============================================================

echo.
echo ==================================================
echo   AI Tutor — Windows Setup
echo ==================================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python not found. Install from https://python.org
    pause
    exit /b 1
)

REM Create venv
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate.bat
echo Virtual environment activated.

REM Upgrade pip
pip install --upgrade pip -q

REM Install deps
echo Installing dependencies...
pip install -r requirements.txt

REM Create data dirs
if not exist "data\pdfs"    mkdir data\pdfs
if not exist "data\indexes" mkdir data\indexes

REM Copy env
if not exist ".env" copy .env.example .env

echo.
echo ==================================================
echo   Setup complete!
echo   Run:  .venv\Scripts\activate
echo         streamlit run app.py
echo   Open: http://localhost:8501
echo ==================================================
pause
