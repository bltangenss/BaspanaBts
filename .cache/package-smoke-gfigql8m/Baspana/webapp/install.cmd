@echo off
setlocal
pushd "%~dp0"
python -c "import sys; assert sys.version_info[:2] == (3,13), 'Install Python 3.13 first'"
if errorlevel 1 goto failed
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Installation complete. Run start.cmd.
popd
pause
exit /b 0
:failed
echo Installation failed. Read the error above.
popd
pause
exit /b 1
