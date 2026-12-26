@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B app.py
) else if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" -B app.py
) else if defined SIGNGUARD_PYTHON (
    "%SIGNGUARD_PYTHON%" -B app.py
) else (
    where py >nul 2>&1
    if errorlevel 1 (
        python -B app.py
    ) else (
        py -3.12 -B app.py
    )
)
if errorlevel 1 (
    echo See README.md for Python 3.12 and dependency setup.
    pause
    exit /b 1
)
exit /b 0
