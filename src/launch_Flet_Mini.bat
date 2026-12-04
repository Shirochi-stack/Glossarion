@echo off
REM Flet Mini: the Flet app in src\mobile as a desktop window, run from source.
REM An optional, minimalist alternative GUI; launch_Glossarion.bat (PySide6) stays the main app.
REM First launch creates src\mobile\.venv and installs its packages (a few minutes); later launches start at once.
setlocal
cd /d "%~dp0mobile"
REM Keep the venv separate: a PYTHONPATH or user site-packages would shadow its packages.
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"

set "VENV_PY=%CD%\.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto setup

REM Find Python 3.12 or newer: the py launcher first, then python on PATH.
set "BASE_PY="
for %%V in (3.12 3.13 3.14) do (
    if not defined BASE_PY (
        py -%%V -c "import sys" >nul 2>&1 && set "BASE_PY=py -%%V"
    )
)
if not defined BASE_PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1 && set "BASE_PY=python"
)
if not defined BASE_PY (
    echo Error: Flet Mini needs Python 3.12 or newer. Install it from https://www.python.org/downloads/
    pause
    exit /b 1
)
echo Creating src\mobile\.venv with %BASE_PY% ...
%BASE_PY% -m venv .venv
if errorlevel 1 (
    echo Error: could not create the virtual environment.
    pause
    exit /b 1
)

:setup
"%VENV_PY%" tools\flet_mini_setup.py
if errorlevel 1 (
    pause
    exit /b 1
)

REM Opens at the desktop size, with the desktop layout.
set "GLOSSARION_FLET_MINI=1"
"%VENV_PY%" app\main.py %*
if errorlevel 1 pause
endlocal
