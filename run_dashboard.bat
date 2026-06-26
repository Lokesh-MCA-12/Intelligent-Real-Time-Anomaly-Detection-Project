@echo off
echo ============================================================
echo   Starting Anomaly Detection Dashboard
echo ============================================================
echo.

set PYTHON=
if exist "venv\Scripts\python.exe" (set PYTHON=venv\Scripts\python.exe)
if "%PYTHON%"=="" (set PYTHON=python)

%PYTHON% -c "import streamlit" >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Streamlit not installed. Run setup_and_run.bat first.
    pause
    exit /b 1
)

echo Dashboard: http://localhost:8501
echo Make sure API server is running.
echo Press Ctrl+C to stop.
echo.
%PYTHON% -m streamlit run dashboard\streamlit_app.py
