@echo off
setlocal
cd /d "%~dp0"
if not defined ISAAC_SIM_PATH set "ISAAC_SIM_PATH=D:\Isaac\Sim"
call "%ISAAC_SIM_PATH%\python.bat" -m handeye.isaac_scene view %*
if errorlevel 1 pause
