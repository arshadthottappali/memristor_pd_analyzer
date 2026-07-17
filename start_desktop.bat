@echo off
setlocal
cd /d "%~dp0"
set "VENV_DIR=%USERPROFILE%\.memristor_pd_analyzer_venv"
if not exist "%VENV_DIR%\Scripts\python.exe" (
    call setup_windows.bat
    if errorlevel 1 exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" desktop_app.py
if errorlevel 1 pause
