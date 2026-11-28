@echo off
setlocal
cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>nul && (
    py -3.11 -c "import fastapi, uvicorn, torch" >nul 2>nul && set "PY_CMD=py -3.11"
)
if "%PY_CMD%"=="" (
    if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    ) else (
        set "PY_CMD=python"
    )
)

echo Starting BehaviorLab Biometric Guard on http://127.0.0.1:8000 ...
echo Safe/Test Mode defaults to ON. Uncheck "Safe/Test Mode" in the UI to arm real Windows shutdown.
start "" http://127.0.0.1:8000
"%PY_CMD%" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
