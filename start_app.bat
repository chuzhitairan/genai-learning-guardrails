@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" code\app\server.py %*
) else (
    python code\app\server.py %*
)
if errorlevel 1 pause
