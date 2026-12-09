@echo off
setlocal
cd /d "%~dp0..\server" || exit /b 1

.venv\Scripts\python.exe download_data.py --subjects 1-109

pause
