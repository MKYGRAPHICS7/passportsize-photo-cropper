@echo off
setlocal
set APP_DIR=%~dp0
set PYTHON=%APP_DIR%.venv\Scripts\python.exe

if not exist "%PYTHON%" (
  echo Python virtual environment was not found.
  echo Run build.ps1 first, or create the .venv and install requirements.txt.
  pause
  exit /b 1
)

"%PYTHON%" "%APP_DIR%passport_cropper.py"
if errorlevel 1 pause
