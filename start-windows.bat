@echo off
cd /d "%~dp0"
where py >nul 2>nul || (echo Python is missing. Install Python 3.13 from https://www.python.org/downloads/ and run this again. & pause & exit /b 1)
if not exist .venv-app\Scripts\python.exe (
  echo First start: setting up. This takes about a minute.
  py -3 -m venv .venv-app || (pause & exit /b 1)
)
if not exist .venv-app\ready (
  .venv-app\Scripts\python -m pip install -q -r requirements-app.txt || (pause & exit /b 1)
  echo ok> .venv-app\ready
)
echo QML Space is running. Your browser will open. Close this window to stop.
.venv-app\Scripts\python -m api
pause
