@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
if errorlevel 1 (
  echo.
  pause
  exit /b 1
)
.venv\Scripts\python webcam_fbt.py %*
pause
