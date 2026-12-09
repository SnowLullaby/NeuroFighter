@echo off
setlocal
cd /d "%~dp0..\server" || exit /b 1

if not exist .venv\Scripts\python.exe (
    py -3.11 -m venv .venv || exit /b 1
)

.venv\Scripts\python.exe -m pip install --upgrade pip

.venv\Scripts\python.exe -m pip install torch ^
    --index-url https://download.pytorch.org/whl/cpu

.venv\Scripts\python.exe -m pip install ^
    numpy ^
    scipy ^
    mne ^
    matplotlib ^
    scikit-learn ^
    fastapi ^
    uvicorn

pause
