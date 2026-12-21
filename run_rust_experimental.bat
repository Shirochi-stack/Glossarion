@echo off
REM Glossarion Rust (experimental): the Tauri v2 + React desktop app in rust\ (rust\desktop + rust\engine), run from source.
REM An experimental alternative GUI; launch_Glossarion.bat (PySide6) stays the main app. It keeps its own data
REM folder (%APPDATA%\io.glossarion.rust), never Glossarion's.
REM   run_rust_experimental.bat          opens the app in development mode (npm run tauri dev)
REM   run_rust_experimental.bat build    builds the release app (npm run tauri build) into rust\desktop\src-tauri\target\release
REM Needs Rust (cargo, with the Microsoft C++ Build Tools) and Node.js 20 or newer; WebView2 comes with Windows 10/11.
REM The first run installs the npm packages and compiles the engine (several minutes); later runs start much faster.
setlocal
cd /d "%~dp0rust\desktop"

where cargo >nul 2>&1
if errorlevel 1 (
    echo Error: Glossarion Rust needs the Rust toolchain ^(cargo^).
    echo Install it from https://rustup.rs/ ^(it also offers the Microsoft C++ Build Tools:
    echo https://visualstudio.microsoft.com/visual-cpp-build-tools/^), then open a new terminal.
    pause
    exit /b 1
)
where npm >nul 2>&1
if errorlevel 1 (
    echo Error: Glossarion Rust needs Node.js 20 or newer ^(npm^). Install it from https://nodejs.org/
    pause
    exit /b 1
)

REM Check for the Tauri CLI, not just the folder: a half-installed node_modules has no tauri command.
if not exist "node_modules\.bin\tauri.cmd" (
    echo Installing the npm packages ^(npm ci^) ...
    call npm ci
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

REM The app carries Glossarion's version (src\app_version.py) so its updater compares like the releases.
call node scripts\sync-version.mjs
if errorlevel 1 (
    pause
    exit /b 1
)

if /i "%~1"=="build" (
    call npm run tauri build
) else (
    call npm run tauri dev
)
if errorlevel 1 pause
endlocal