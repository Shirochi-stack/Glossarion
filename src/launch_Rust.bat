@echo off
REM Glossarion Rust (experimental), run from source: starts ..\run_rust_experimental.bat from here.
REM   launch_Rust.bat          opens the app in development mode
REM   launch_Rust.bat build    builds the release app
REM launch_Glossarion.bat (PySide6) stays the main app.
setlocal
REM rustup puts cargo in %USERPROFILE%\.cargo\bin; a terminal opened before the install may not have it on PATH yet.
where cargo >nul 2>&1
if errorlevel 1 if exist "%USERPROFILE%\.cargo\bin\cargo.exe" set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
call "%~dp0..\run_rust_experimental.bat" %*
endlocal
