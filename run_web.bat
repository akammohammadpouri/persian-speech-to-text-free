@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%~dp0app\.venv\Scripts\python.exe"
if not exist "%PY%" goto :no_venv
"%PY%" "%~dp0app\cli.py" web
if errorlevel 1 pause
exit /b %errorlevel%

:no_venv
echo [ERROR] Virtual environment app\.venv was not found.
echo Please double-click setup_windows.bat first to install everything automatically.
echo Or run manually: python -m venv app\.venv ^&^& app\.venv\Scripts\python.exe -m pip install -r app\requirements.txt
pause
exit /b 1
