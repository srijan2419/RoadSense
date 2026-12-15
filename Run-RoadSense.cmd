@echo off
setlocal
cd /d "%~dp0"
title RoadSense - keep this window open during the demo
set "PY=%LOCALAPPDATA%\RoadSense\training-venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Install the project dependencies first. See README.md.
    pause
    exit /b 1
)
"%PY%" -B -u launch.py
if errorlevel 1 pause
