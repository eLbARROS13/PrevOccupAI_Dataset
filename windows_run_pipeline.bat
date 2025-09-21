@echo off
setlocal enableextensions

rem Determine project directory (strip trailing backslash)
set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"

if not exist "%PROJECT_DIR%\venv" (
    echo Creating virtual environment...
    python -m venv "%PROJECT_DIR%\venv"
)

call "%PROJECT_DIR%\venv\Scripts\activate.bat"

python --version

python -m pip install --upgrade pip
python -m pip install -r "%PROJECT_DIR%\requirements.txt"

set "HAR_DATA_PATH=%PROJECT_DIR%\data\extracted_features"
set "HAR_AVAILABLE_NORMALIZATIONS=minmax,standard,none"
set "HAR_BEST_NORMALIZATION=minmax"
set "HAR_WINDOW_SIZE=5000"
set "HAR_RESULTS_DIR=%PROJECT_DIR%\HAR_results"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

python "%PROJECT_DIR%\har_pipeline.py"

endlocal
