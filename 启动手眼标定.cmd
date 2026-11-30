@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist "runtime\python.exe" (
    "runtime\python.exe" -X utf8 -m handeye.gui
) else (
    python -m handeye.gui
)
if errorlevel 1 (
    pause
    exit /b 1
)
