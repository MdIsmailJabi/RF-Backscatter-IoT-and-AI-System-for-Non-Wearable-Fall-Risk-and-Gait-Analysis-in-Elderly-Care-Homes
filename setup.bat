@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python Launcher not found. Install Python 3.12 and enable the launcher.
    exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
    echo npm not found. Install Node.js LTS, then run setup.bat again.
    exit /b 1
)

set "APP_ENV=%USERPROFILE%\rf-fall-sim-python312"
if not exist "%APP_ENV%\Scripts\python.exe" (
    py -3.12 -m venv "%APP_ENV%"
    if errorlevel 1 exit /b 1
)

"%APP_ENV%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

call npm install
if errorlevel 1 exit /b 1

echo Setup complete. Start the dashboard with run.bat.
