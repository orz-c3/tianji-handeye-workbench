@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
python -m handeye.compare_models %*
if errorlevel 1 pause
