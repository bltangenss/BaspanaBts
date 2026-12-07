@echo off
pushd "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -X utf8 run.py
) else (
  python -X utf8 run.py
)
if errorlevel 1 pause
popd
