@echo off
setlocal enabledelayedexpansion

:: RCSIM AI Forge - Installer (V9.4 ENG)
:: Automated WSL & Hailo DFC Setup

title RCSIM AI FORGE - INSTALL ENVIRONMENT

echo ============================================================
echo      RCSIM AI FORGE - HAILO ENVIRONMENT INSTALLER
echo ============================================================
echo.

:: 1. Check for DFC Compiler
if not exist "hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl" (
    echo [ERROR] hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl not found!
    echo Please place the .whl file in the main folder and restart.
    pause
    exit /b
)

:: 2. Check WSL status
echo [*] Checking WSL status...
wsl --list >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] WSL not detected or not installed. Starting installation...
    wsl --install -d Ubuntu-22.04
    echo [IMPORTANT] Please RESTART YOUR COMPUTER and run this script again.
    pause
    exit /b
)

:: 3. Run Linux backend setup
echo [*] Starting Linux Backend Setup (Ubuntu 22.04)...
echo [NOTE] You may be asked for your Linux password (sudo).
wsl -d Ubuntu-22.04 bash -c "sudo chmod +x ./wsl_backend/setup_linux.sh && sudo ./wsl_backend/setup_linux.sh"

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Installation failed. Please check the logs above.
) else (
    echo.
    echo ============================================================
    echo [SUCCESS] Hailo Environment is ready!
    echo Use '2_CONVERT_MODEL.bat' to start.
    echo ============================================================
)

pause
