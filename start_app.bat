@echo off
chcp 65001 >nul
echo ============================================================
echo   启动《AI 辅助学习拐杖效应：统计建模与教学护栏评估系统》
echo ============================================================
cd /d "%~dp0"
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run code/app/app.py
) else (
    streamlit run code/app/app.py
)
pause
