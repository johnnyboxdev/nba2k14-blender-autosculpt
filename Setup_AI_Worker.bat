@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ==============================================================
echo   NBA 2K14 Blender Auto-Sculpt -- RTX GPU AI Worker Setup
echo ==============================================================
echo.

REM 1. Locate Python 3.10-3.13 on Windows
set "PY_CMD="
where py >nul 2>&1 && (
    py -3.12 --version >nul 2>&1 && set "PY_CMD=py -3.12"
)
if "%PY_CMD%"=="" (
    where py >nul 2>&1 && (
        py -3.11 --version >nul 2>&1 && set "PY_CMD=py -3.11"
    )
)
if "%PY_CMD%"=="" (
    where py >nul 2>&1 && (
        py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
    )
)
if "%PY_CMD%"=="" (
    where python >nul 2>&1 && set "PY_CMD=python"
)
if "%PY_CMD%"=="" (
    echo [ERROR] Python 3 was not found! Please install Python 3.11 or 3.12 from https://www.python.org/downloads/
    echo         and check "Add python.exe to PATH".
    pause
    exit /b 1
)

echo [1/5] Using Python: %PY_CMD%
%PY_CMD% --version
echo.

REM 2. Create isolated .venv so we never touch Blender's embedded Python
if not exist ".venv\Scripts\python.exe" (
    echo [2/5] Creating isolated virtual environment (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv!
        pause
        exit /b 1
    )
) else (
    echo [2/5] Reusing existing .venv virtual environment.
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel

REM 3. Detect NVIDIA RTX GPU and install CUDA PyTorch for Depth Anything V2
echo.
echo [3/5] Installing PyTorch (checking for NVIDIA RTX GPU)...
where nvidia-smi >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo     NVIDIA GPU detected! Installing PyTorch with CUDA support...
    "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo     cu124 wheel unavailable for this Python version -- trying cu126...
        "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    )
    if errorlevel 1 (
        echo     Trying default PyTorch wheel...
        "%VENV_PY%" -m pip install torch torchvision
    )
) else (
    echo     No NVIDIA GPU detected -- installing CPU PyTorch...
    "%VENV_PY%" -m pip install torch torchvision
)

REM 4. Install MediaPipe, Pillow, NumPy, Transformers (Depth Anything V2)
echo.
echo [4/5] Installing MediaPipe + Depth Anything V2 dependencies...
"%VENV_PY%" -m pip install -r ai_worker\requirements.txt
if errorlevel 1 (
    echo [WARNING] Full requirements had an issue -- ensuring core MediaPipe + Pillow + NumPy are installed...
    "%VENV_PY%" -m pip install mediapipe pillow numpy
)

REM 5. Pre-download MediaPipe Face Landmarker model & verify GPU health
echo.
echo [5/5] Pre-downloading MediaPipe Face Landmarker (~3.7 MB) & checking RTX GPU...
"%VENV_PY%" -c "import ai_worker.analyze_face as af; p = af._ensure_landmarker_model(); print('Model cached:', p)"
"%VENV_PY%" ai_worker\analyze_face.py --mode health
echo.
echo ==============================================================
echo   SETUP COMPLETE!
echo   Next: Install nba2k14_autosculpt_addon.zip in Blender 5.1:
echo     Edit ^> Preferences ^> Get Extensions ^> v ^> Install from Disk
echo   (Or drag-and-drop nba2k14_autosculpt_addon.zip onto Blender!)
echo ==============================================================
pause
