@echo off
setlocal enabledelayedexpansion

:: RCSIM AI Forge - Launcher (V9.5 Bilingual)
:: Dedicated for Hailo Converter

title RCSIM AI FORGE - CONVERT MODEL / KONWERTUJ MODEL

:: Get Windows path in WSL format
set "WSL_PATH="
for /f "delims=" %%i in ('wsl -d Ubuntu-22.04 wslpath -u "%cd%"') do set "WSL_PATH=%%i"

if "%WSL_PATH%"=="" (
    echo [ERROR/BLAD] Failed to determine WSL path / Nie udalo sie ustalic sciezki WSL.
    pause
    exit /b
)

echo [*] Starting Hailo Converter in WSL... / Uruchamianie konwertera...
:: Use absolute path to the environment in /root/
wsl -d Ubuntu-22.04 bash -c "cd '%WSL_PATH%' && sudo /root/miniconda3/envs/hailo_env/bin/python3 src/hailo_converter.py"

if %errorlevel% neq 0 (
    echo.
    echo [INFO] Converter finished / Konwerter zakonczyl prace.
    pause
)
