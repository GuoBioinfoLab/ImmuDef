@echo off
rem Run the unit tests (no cache files are written into the repository).
setlocal
set PYTHON=D:\Anaconda\envs\bioinfo\python.exe
cd /d "%~dp0.."
set PYTHONDONTWRITEBYTECODE=1
"%PYTHON%" -m pytest tests -p no:cacheprovider -q %*
echo.
pause
