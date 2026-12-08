@echo off
rem Score a count table with config\single_sample.yaml.
rem Usage: run_score_example.bat --input D:\data\sample_counts.csv --outdir results\my_sample
rem (python run_immudef_score.py --help lists all options)
setlocal
set PYTHON=D:\Anaconda\envs\bioinfo\python.exe
cd /d "%~dp0.."
set PYTHONDONTWRITEBYTECODE=1
"%PYTHON%" run_immudef_score.py --config config\single_sample.yaml %*
echo.
pause
