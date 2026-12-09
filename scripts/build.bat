@echo off
setlocal
cd /d "%~dp0..\server" || exit /b 1

.venv\Scripts\python.exe -m pip install pyinstaller || exit /b 1

.venv\Scripts\python.exe -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --onedir ^
    --name NeuroFighterServer ^
    --collect-all mne ^
    --collect-all uvicorn ^
    --collect-all torch ^
    --copy-metadata mne ^
    --hidden-import scipy.special._cdflib ^
    server.py || exit /b 1

mkdir dist\NeuroFighterServer\models
copy /y models\model.pt dist\NeuroFighterServer\models\model.pt
copy /y podvorotnia.jpg dist\NeuroFighterServer\podvorotnia.jpg

pause
