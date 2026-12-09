@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0package_release.ps1"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Packaging failed.
pause
exit /b %RESULT%
