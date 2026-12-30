@echo off
setlocal
cd /d "%~dp0"

set "APP_ENV=%USERPROFILE%\rf-fall-sim-python312"
if not exist "%APP_ENV%\Scripts\python.exe" (
    echo Run setup.bat before starting the dashboard.
    exit /b 1
)
if not exist "node_modules\three\build\three.module.js" (
    echo Three.js is missing. Run setup.bat before starting the dashboard.
    exit /b 1
)

set "RF_PORT=8081"
if not "%~1"=="" set "RF_PORT=%~1"
"%APP_ENV%\Scripts\python.exe" -m uvicorn app:create_app --factory --host 127.0.0.1 --port %RF_PORT%
