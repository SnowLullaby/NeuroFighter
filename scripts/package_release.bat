@echo off
setlocal
cd /d "%~dp0..\server" || exit /b 1

if not exist dist\NeuroFighterServer\NeuroFighterServer.exe (
    echo Run build.bat first.
    pause
    exit /b 1
)

if not exist "..\godotProject" (
    echo The godotProject folder was not found.
    pause
    exit /b 1
)

powershell -NoProfile ^
    -ExecutionPolicy Bypass ^
    -File "%~dp0package_release.ps1"

if errorlevel 1 (
    echo Packaging failed.
    pause
    exit /b 1
)

echo Archive NeuroFighter-release.zip has been created.
pause
exit /b 0
