@echo off
echo ============================================================
echo   Lightweight Anomaly Detection Platform - Setup
echo ============================================================
echo.

:: Try multiple Python locations
set PYTHON=
where python >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON=python
    goto :found
)
where python3 >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON=python3
    goto :found
)
:: Check common install locations
if exist "C:\Python313\python.exe" (set PYTHON=C:\Python313\python.exe & goto :found)
if exist "C:\Python312\python.exe" (set PYTHON=C:\Python312\python.exe & goto :found)
if exist "C:\Python311\python.exe" (set PYTHON=C:\Python311\python.exe & goto :found)
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (set PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe & goto :found)
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (set PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe & goto :found)
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (set PYTHON=%LOCALAPPDATA%\Programs\Python\Python311\python.exe & goto :found)

echo ============================================================
echo   [ERROR] Python not found on your system!
echo ============================================================
echo.
echo   Please install Python 3.11 or newer:
echo.
echo   Option 1 (Recommended): Download from https://www.python.org/downloads/
echo     - Click "Download Python 3.12.x"
echo     - Run the installer
echo     - IMPORTANT: Check "Add Python to PATH" checkbox
echo     - Click "Install Now"
echo.
echo   Option 2: Use Microsoft Store
echo     - Open Microsoft Store
echo     - Search for "Python 3.12"
echo     - Click Install
echo.
echo   After installing, CLOSE this window and run this script again.
echo ============================================================
echo.
pause
exit /b 1

:found
echo Found Python: %PYTHON%
%PYTHON% --version
echo.

echo ============================================================
echo   [1/4] Creating virtual environment...
echo ============================================================
%PYTHON% -m venv venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create virtual environment
    pause
    exit /b 1
)
echo OK - Virtual environment created
echo.

echo ============================================================
echo   [2/4] Installing dependencies (this may take a few minutes)...
echo ============================================================
venv\Scripts\pip.exe install -r requirements.txt
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Failed to install some dependencies.
    echo This can happen if you need Visual C++ Build Tools for faiss-cpu.
    echo Try: pip install scikit-learn numpy pandas scipy joblib fastapi uvicorn httpx apscheduler plotly streamlit python-dotenv
    pause
    exit /b 1
)
echo.
echo OK - All dependencies installed
echo.

echo ============================================================
echo   [3/4] Checking Groq API key...
echo ============================================================
if not exist .env (
    echo GROQ_API_KEY=your-groq-api-key-here> .env
    echo GROQ_MODEL=llama-3.3-70b-versatile>> .env
    echo API_PORT=8000>> .env
    echo DASHBOARD_PORT=8501>> .env
    echo LOG_LEVEL=INFO>> .env
    echo.
    echo [ACTION NEEDED] Edit .env file and add your Groq API key:
    echo   Get one free at: https://console.groq.com/keys
    echo.
    notepad .env
    pause
)
echo OK - .env file found
echo.

echo ============================================================
echo   [4/4] Training model and starting platform...
echo.
echo   API Server:  http://localhost:8000
echo   API Docs:    http://localhost:8000/docs
echo   Dashboard:   Run run_dashboard.bat in another terminal
echo.
echo   Press Ctrl+C to stop.
echo ============================================================
echo.

venv\Scripts\python.exe run_all.py
