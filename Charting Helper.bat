@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_CMD="
set "PYTHON_ARGS="

where py >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py"
    set "PYTHON_ARGS=-3"
)

if not defined PYTHON_CMD (
    where python >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_CMD=python"
    )
)

if not defined PYTHON_CMD (
    echo Python was not found.
    echo.
    where winget >nul 2>&1
    if not errorlevel 1 (
        echo Installing Python 3.12 automatically...
        winget install --id Python.Python.3.12 -e --source winget --accept-source-agreements --accept-package-agreements
        if errorlevel 1 (
            echo Automatic Python installation failed.
            pause
            exit /b 1
        )
        set "PYTHON_CMD=py"
        set "PYTHON_ARGS=-3"
    ) else (
        echo Please install Python 3.12 or later, then run this file again.
        pause
        exit /b 1
    )
)

%PYTHON_CMD% %PYTHON_ARGS% --version >nul 2>&1
if errorlevel 1 (
    echo Python could not start. Please install Python 3.12 or later.
    pause
    exit /b 1
)

set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo Creating the tool environment...
    %PYTHON_CMD% %PYTHON_ARGS% -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo Could not create the virtual environment.
        pause
        exit /b 1
    )
)

"%VENV_PYTHON%" -c "import pandas, numpy, openpyxl, xlrd" >nul 2>&1
if errorlevel 1 (
    echo Installing the required Python packages...
    "%VENV_PYTHON%" -m pip install --upgrade pip
    "%VENV_PYTHON%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo Package installation failed. Check the internet connection and try again.
        pause
        exit /b 1
    )
)

"%VENV_PYTHON%" "%~dp0weighted_crosstab.py" --gui
if errorlevel 1 (
    echo.
    echo Cross-tab failed. Review the error above.
) else (
    echo.
    echo Cross-tab completed.
)
pause
