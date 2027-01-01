@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 py -3.12 -m venv .venv || goto failed
)
if not exist ".venv\ready-v12" (
 .venv\Scripts\python.exe -m pip install -r backend\requirements.txt || goto failed
 type nul > .venv\ready-v12
)
.venv\Scripts\python.exe start.py
:failed
pause
