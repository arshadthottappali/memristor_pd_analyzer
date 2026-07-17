@echo off
setlocal
cd /d "%~dp0"
set "VENV_DIR=%USERPROFILE%\.memristor_pd_analyzer_build"

if not exist "%VENV_DIR%\Scripts\python.exe" (
    python -m venv "%VENV_DIR%"
    if errorlevel 1 goto :failure
)

"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failure
"%VENV_DIR%\Scripts\python.exe" -m pip install -r requirements-build.txt
if errorlevel 1 goto :failure

"%VENV_DIR%\Scripts\python.exe" -m PyInstaller --noconfirm --clean MemristorPDAnalyzer.spec
if errorlevel 1 goto :failure

copy /y "PORTABLE_README.txt" "dist\MemristorPDAnalyzer\PORTABLE_README.txt" >nul
if exist "dist\MemristorPDAnalyzer-portable-windows.zip" del /q "dist\MemristorPDAnalyzer-portable-windows.zip"
powershell -NoProfile -ExecutionPolicy Bypass -Command "Compress-Archive -Path 'dist\MemristorPDAnalyzer' -DestinationPath 'dist\MemristorPDAnalyzer-portable-windows.zip' -CompressionLevel Optimal"
if errorlevel 1 goto :failure

echo.
echo Portable application created successfully:
echo %CD%\dist\MemristorPDAnalyzer\MemristorPDAnalyzer.exe
echo %CD%\dist\MemristorPDAnalyzer-portable-windows.zip
echo.
echo No installation or administrator permission is normally required for users.
pause
exit /b 0

:failure
echo.
echo Portable build failed. Review the messages above.
pause
exit /b 1
