@echo off
cd /d "%~dp0"
if not exist ".venv\ready-v12" (
 echo Start Start-V12.cmd once first.
 pause
 exit /b 1
)
set PYTHONUTF8=1
.venv\Scripts\python.exe verify.py > comparison.txt 2>&1
if errorlevel 1 (echo Check incomplete. Review comparison.txt.) else (echo All comparisons completed.)
type comparison.txt
pause
