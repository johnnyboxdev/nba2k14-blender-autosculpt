@echo off
setlocal
cd /d "%~dp0"

echo ==============================================================
echo   NBA 2K14 Blender Auto-Sculpt -- RTX GPU AI Worker Setup
echo ==============================================================
echo.

REM 1. Locate Python 3 on Windows (prefer 3.12 / 3.11 if installed, else default py -3 / python)
set "PY_CMD="
where py >nul 2>&1
if errorlevel 1 goto try_python_exe

py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3.12"
    goto found_python
)
py -3.11 --version >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3.11"
    goto found_python
)
py -3 --version >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3"
    goto found_python
)

:try_python_exe
where python >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
    goto found_python
)

echo [ERROR] Python 3 was not found! Please install Python 3.12 from https://www.python.org/downloads/
echo         and check "Add python.exe to PATH".
pause
exit /b 1

:found_python
echo [1/5] Using Python: %PY_CMD%
%PY_CMD% --version
echo.

REM 2. Create isolated .venv so we never touch Blender's embedded Python
if exist ".venv\Scripts\python.exe" goto venv_exists
echo [2/5] Creating isolated virtual environment in .venv ...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create .venv!
    pause
    exit /b 1
)
goto venv_ready

:venv_exists
echo [2/5] Reusing existing .venv virtual environment.

:venv_ready
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel

REM 3. Detect NVIDIA RTX GPU and install CUDA PyTorch for Depth Anything V2
echo.
echo [3/5] Installing PyTorch and checking for NVIDIA RTX GPU...
where nvidia-smi >nul 2>&1
if errorlevel 1 goto install_cpu_torch

echo     NVIDIA GPU detected! Installing PyTorch with CUDA support...
"%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if not errorlevel 1 goto torch_done
echo     cu128 wheel unavailable -- trying cu126...
"%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
if not errorlevel 1 goto torch_done
echo     cu126 wheel unavailable -- trying cu124...
"%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if not errorlevel 1 goto torch_done
echo     Trying default PyTorch wheel...
"%VENV_PY%" -m pip install torch torchvision
goto torch_done

:install_cpu_torch
echo     No NVIDIA GPU detected -- installing CPU PyTorch...
"%VENV_PY%" -m pip install torch torchvision

:torch_done
REM 4. Install MediaPipe, Pillow, NumPy, Transformers for Depth Anything V2
echo.
echo [4/5] Installing MediaPipe + Depth Anything V2 dependencies...
"%VENV_PY%" -m pip install -r ai_worker\requirements.txt
if errorlevel 1 (
    echo [WARNING] Full requirements had an issue -- ensuring core MediaPipe + Pillow + NumPy are installed...
    "%VENV_PY%" -m pip install mediapipe pillow numpy
)

REM 5. Pre-download MediaPipe Face Landmarker model and verify GPU health
echo.
echo [5/5] Pre-downloading MediaPipe Face Landmarker model and checking RTX GPU...
"%VENV_PY%" -c "import ai_worker.analyze_face as af; p = af._ensure_landmarker_model(); print('Model cached:', p)"
"%VENV_PY%" ai_worker\analyze_face.py --mode health
echo.
echo ==============================================================
echo   SETUP COMPLETE!
echo   Go back to Blender 5.1 -> 2K14 Sculpt tab -> click Check!
echo ==============================================================
pause
