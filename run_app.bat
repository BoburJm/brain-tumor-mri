@echo off
rem Double-click to start the app (Windows). It opens http://127.0.0.1:7860 in the browser when it is ready.
rem Close this window (or press Ctrl+C) to stop the app.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo No .venv found in %CD%.
  echo Create it first, see README.md, section "Quick start: run the application".
  pause
  exit /b 1
)
echo Starting the brain tumor MRI app... the first start takes about 10-30 seconds.
".venv\Scripts\python.exe" app\app.py --open %*
pause
