@echo off
cd /d "%~dp0"
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\pyinstaller --noconsole --onedir --collect-all faster_whisper --collect-all ctranslate2 --name Voice2txt app.py
echo 完成：dist\Voice2txt\Voice2txt.exe （請把 models 資料夾複製到同目錄）
pause
