@echo off
setlocal
pushd "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -X utf8 -m ml.rag_setup
) else (
  python -X utf8 -m ml.rag_setup
)
if errorlevel 1 goto failed
echo Local RAG files prepared. Run start.cmd and open the assistant.
popd
pause
exit /b 0
:failed
echo RAG preparation failed. Read the error above. Existing files were preserved.
popd
pause
exit /b 1
