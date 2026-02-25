@echo off
REM Setup script for CUAD fine-tuning

echo Installing dependencies...
pip install -r requirements.txt

if %ERRORLEVEL% NEQ 0 (
    echo Failed to install dependencies
    exit /b 1
)

echo.
echo Dependencies installed successfully!
echo.
echo Starting fine-tuning...
echo This will download the CUAD dataset and model on first run.
echo.
python finetune_cuad.py

pause
