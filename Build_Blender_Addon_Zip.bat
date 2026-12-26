@echo off
setlocal
cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>&1 && (
    py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
)
if "%PY_CMD%"=="" (
    where python >nul 2>&1 && set "PY_CMD=python"
)
if "%PY_CMD%"=="" (
    echo [ERROR] Python 3 was not found in PATH.
    pause
    exit /b 1
)

%PY_CMD% build_addon_zip.py
echo.
echo Drag-and-drop nba2k14_autosculpt_addon.zip into Blender 5.1 (or use Edit ^> Preferences ^> Get Extensions ^> Install from Disk).
pause
