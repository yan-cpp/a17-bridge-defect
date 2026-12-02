@echo off
cd /d "D:\zm\newA\a17-bridge-defect"
set "PY=C:\Program Files\Python313\python.exe"
set "PYTHONPATH=%CD%\src"

echo ============================================
echo Python being used: %PY%
"%PY%" -c "import sys, cv2, ultralytics; print('Python', sys.version.split()[0]); print('cv2', cv2.__version__); print('ultralytics', ultralytics.__version__)"
if errorlevel 1 (
  echo.
  echo [Setup] Dependencies not found. Installing, first run can take several minutes...
  "%PY%" -m pip install -r requirements-ml.txt
  echo.
  echo Re-checking...
  "%PY%" -c "import sys, cv2, ultralytics; print('Python', sys.version.split()[0]); print('cv2', cv2.__version__); print('ultralytics', ultralytics.__version__)"
  if errorlevel 1 (
    echo.
    echo [ERROR] Install still failed. Please run manually:
    echo   "%PY%" -m pip install -r requirements-ml.txt
    pause
    exit /b 1
  )
)
echo ============================================
echo Starting A17 demo at http://127.0.0.1:8765
set "MODEL=weights\a17_seg_v3_frozen.pt"
if exist "weights\a17_seg_v3_frozen.engine" set "MODEL=weights\a17_seg_v3_frozen.engine"
"%PY%" -m a17.demo_server --model "%MODEL%" --calibration configs/calibration_v2.json --port 8765
pause
