@echo off
setlocal
cd /d "%~dp0"
title Jarvis setup
if not exist "install.py" (
  echo Please extract the whole zip first, then run Setup from the extracted folder.
  pause
  exit /b 1
)
echo This installs Jarvis in this folder. It needs internet and about 8 GB of free space.
echo It also installs Python 3.12 if you do not have it, plus PyTorch and the Bonsai-2:2b AI model.
echo Do not move this folder afterwards. Close this window now if you want to stop.
pause
set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%PY%" goto have
set "PY=%ProgramFiles%\Python312\python.exe"
if exist "%PY%" goto have
winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements
set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%PY%" goto have
echo Python did not install. Get Python 3.12 from https://www.python.org/downloads/ and run Setup again.
pause
exit /b 1
:have
if not exist "venv\Scripts\python.exe" "%PY%" -m venv venv
"venv\Scripts\python.exe" install.py
if errorlevel 1 echo Setup stopped because of the error above. Check your internet and run Setup again.
pause
