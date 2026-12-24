@echo off
setlocal
if exist "%~dp0..\.venv\Scripts\python.exe" (
    "%~dp0..\.venv\Scripts\python.exe" -X utf8 -B "%~dp0app.py"
) else (
    where py >nul 2>nul
    if errorlevel 1 (
        python -X utf8 -B "%~dp0app.py"
    ) else (
        py -3 -X utf8 -B "%~dp0app.py"
    )
)
if errorlevel 1 pause
