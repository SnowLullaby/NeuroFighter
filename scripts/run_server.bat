@echo off
setlocal
cd /d "%~dp0..\server" || exit /b 1

.venv\Scripts\python.exe server.py

pause
