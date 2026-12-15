@echo off
setlocal
cd /d "%~dp0"
py -3 -B launch.py --stop
