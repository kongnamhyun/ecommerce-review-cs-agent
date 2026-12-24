@echo off
setlocal
set "REVIEW_PY=%USERPROFILE%\Desktop\Windows-Review-Tool-KoELECTRA\.venv\Scripts\python.exe"
if exist "%REVIEW_PY%" goto existing
where py.exe >nul 2>nul
if errorlevel 1 goto missing
py -3 -I -X utf8 -B "%~dp0update_har_import.py" %*
goto done
:existing
"%REVIEW_PY%" -I -X utf8 -B "%~dp0update_har_import.py" %*
goto done
:missing
echo UPDATE FAILED: Could not find Python on the development PC.
pause
exit /b 1
:done
set "REVIEW_EXIT=%ERRORLEVEL%"
pause
exit /b %REVIEW_EXIT%
