@echo off
REM Runs the EGX derivatives logger once. Used by Windows Task Scheduler (see setup_daily_task.bat).
cd /d "%~dp0"

set "PY="
if exist "%USERPROFILE%\anaconda3\python.exe"  set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if not defined PY set "PY=python"

"%PY%" egx_derivatives_logger.py >> logger_console.txt 2>&1
