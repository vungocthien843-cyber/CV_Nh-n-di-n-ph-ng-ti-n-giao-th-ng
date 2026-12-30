@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Chua co moi truong Python. Hay lam buoc Cai dat trong README.md truoc.
  pause
  exit /b 1
)
echo Dang mo demo, vui long doi. Dong cua so nay de tat demo.
"%PY%" -m streamlit run 5_demo\app.py
pause
