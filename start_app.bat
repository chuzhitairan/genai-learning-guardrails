@echo off
chcp 65001 >nul
echo ============================================================
echo   启动：AI 辅助学习的拐杖效应——统计建模与教学护栏评估系统
echo ============================================================
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" code/app/server.py
) else (
    python code/app/server.py
)
pause
