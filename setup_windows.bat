@echo off
setlocal
cd /d "%~dp0"
set "VENV_DIR=%USERPROFILE%\.memristor_pd_analyzer_venv"
if not exist "%VENV_DIR%\Scripts\python.exe" (
    python -m venv "%VENV_DIR%"
)
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
"%VENV_DIR%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Setup failed. Check your Python installation and internet connection.
    pause
    exit /b 1
)
echo Setup completed successfully in %VENV_DIR%.
pause
