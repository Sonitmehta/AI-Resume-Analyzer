@echo off
title AI Resume Analyzer & ATS Optimizer
echo ========================================================
echo   Launching AI Resume Analyzer & ATS Optimizer...
echo ========================================================
echo.

cd /d "%~dp0"

echo [1/2] Checking Python environment...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found on your system PATH!
    echo Please install Python 3.9+ or add it to your Environment Variables.
    echo.
    pause
    exit /b
)

echo [2/2] Starting Streamlit Web Server...
echo The app will open automatically in your browser at http://localhost:8501
echo Press Ctrl+C in this terminal anytime to stop the server.
echo ========================================================
echo.

python -m streamlit run app.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] An issue occurred while running Streamlit.
    echo Make sure dependencies are installed by running:
    echo   pip install -r requirements.txt
    echo.
    pause
)
