@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "NO_PAUSE="
if /i "%~1"=="--no-pause" set "NO_PAUSE=1"

echo ============================================================
echo   Gemini Meeting Speech-to-Text - Windows Setup
echo ============================================================
echo.

set "SYS_PY="
py -3.13 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.13"
if defined SYS_PY goto :found_python

py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.12"
if defined SYS_PY goto :found_python

py -3.11 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.11"
if defined SYS_PY goto :found_python

py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3"
if defined SYS_PY goto :found_python

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=python"
if defined SYS_PY goto :found_python

goto :no_python

:found_python
echo [1/4] Detected Python: %SYS_PY%
%SYS_PY% --version

if not exist "%~dp0input_audio" mkdir "%~dp0input_audio"
if not exist "%~dp0output_notes" mkdir "%~dp0output_notes"

set "VENV_PY=%~dp0app\.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :venv_ready

echo [2/4] Creating virtual environment app\.venv ...
%SYS_PY% -m venv "%~dp0app\.venv"
if errorlevel 1 goto :venv_error
goto :install_deps

:venv_ready
echo [2/4] Virtual environment app\.venv already exists. Keeping it.

:install_deps
echo [3/4] Installing and updating required packages...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto :pip_error
"%VENV_PY%" -m pip install -r "%~dp0app\requirements.txt"
if errorlevel 1 goto :pip_error

echo [4/4] Checking .env configuration...
if exist "%~dp0.env" goto :env_exists
if not exist "%~dp0app\.env.example" goto :no_env_example

copy /y "%~dp0app\.env.example" "%~dp0.env" >nul
if errorlevel 1 goto :env_copy_error
echo.
echo [IMPORTANT] Created .env from app\.env.example.
echo Get your free Gemini API key at: https://aistudio.google.com/apikey
echo Paste your key after GEMINI_API_KEY= in .env and save it.
if not defined NO_PAUSE start "" notepad "%~dp0.env"
goto :done

:env_exists
echo .env already exists. Keeping your existing API key untouched.
goto :done

:no_env_example
echo [WARNING] app\.env.example not found. Please create .env with GEMINI_API_KEY=your_key
goto :done

:done
echo.
echo ============================================================
echo   Setup complete!
echo   Next steps:
echo     1. Make sure GEMINI_API_KEY is saved in .env
echo     2. Turn on VPN if inside Iran
echo     3. Double-click run_web.bat to launch the web UI
echo ============================================================
if not defined NO_PAUSE pause
exit /b 0

:no_python
echo [ERROR] Python 3.10+ (recommended 3.11 - 3.13) was not found.
echo Download Python from: https://www.python.org/downloads/
echo IMPORTANT: Check "Add python.exe to PATH" during installation.
if not defined NO_PAUSE pause
exit /b 1

:venv_error
echo [ERROR] Failed to create virtual environment at app\.venv
if not defined NO_PAUSE pause
exit /b 1

:pip_error
echo [ERROR] Failed to install dependencies from app\requirements.txt
echo Check your internet connection (or VPN if needed) and re-run setup_windows.bat.
if not defined NO_PAUSE pause
exit /b 1

:env_copy_error
echo [ERROR] Failed to create .env from app\.env.example
if not defined NO_PAUSE pause
exit /b 1
