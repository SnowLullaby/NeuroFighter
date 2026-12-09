@echo off
setlocal
cd /d "%~dp0..\server" || exit /b 1

.venv\Scripts\python.exe train.py ^
    --subjects 1-109 ^
    --val-subjects 37-43 ^
    --test-subjects 44-50 ^
    --epochs 20 ^
    --patience 5 ^
    --batch 64 ^
    --device auto

pause
