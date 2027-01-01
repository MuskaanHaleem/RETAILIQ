@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 py -3.12 -m venv .venv || goto failed
)
if not exist ".venv\installed-v3" (
 .venv\Scripts\python.exe -m pip install -r backend\requirements.txt || goto failed
 type nul > .venv\installed-v3
)
pushd frontend
if not exist "node_modules\.bin\vite.cmd" (
 call npm.cmd ci || goto failed
)
popd
set "IDEAS_MODE=demo"
set "IDEAS_PUBLIC_ORIGIN=http://127.0.0.1:5173"
set "PYTHONPATH=backend"
set "IDEAS_DATA_ROOT=%CD%"
start "IDEAS API" cmd /k ".venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
cd frontend
call npm.cmd run dev -- --strictPort --port 5173 --open
:failed
pause
