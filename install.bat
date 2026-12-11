
@echo off
title Astronomy Detection - Dependency Installer
color 0D

echo.
echo Installing Python dependencies...
echo.

python -m pip install --upgrade pip

python -m pip install numpy opencv-python pillow scipy sep astropy

echo.
if errorlevel 1 (
    echo Installation failed!
) else (
    echo All dependencies installed successfully!
)

echo.
pause
