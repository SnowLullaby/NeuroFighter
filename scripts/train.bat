@echo off
setlocal
cd /d "%~dp0..\server" || exit /b 1
if exist models\model.pt copy /y models\model.pt models\model_previous.pt >nul
.venv\Scripts\python.exe train.py --subjects 1-109 --val-subjects 37-43 --test-subjects 44-50 --results results/universal_v7
pause
