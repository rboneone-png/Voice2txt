@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
  echo 首次執行：建立環境並安裝套件（需連網）...
  python -m venv .venv || (echo 請先安裝 Python 3.10+ 並勾選 Add to PATH & pause & exit /b 1)
  .venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
)
.venv\Scripts\python app.py
