@echo off
setlocal
title Build PredictionPerkHUD.exe
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY (
  echo [!] Python 3.10+ not found. Install from python.org ^(tick "Add to PATH"^).
  pause & exit /b 1
)

echo [1/4] Creating clean virtual env...
if exist .venv rmdir /s /q .venv
%PY% -m venv .venv || (echo [!] venv failed & pause & exit /b 1)
call .venv\Scripts\activate.bat

echo [2/4] Installing dependencies...
python -m pip install --upgrade pip wheel setuptools >nul
pip install -r requirements.txt || (echo [!] pip install failed & pause & exit /b 1)

echo [3/4] Building single-file EXE...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
pyinstaller --noconfirm --clean PredictionPerkHUD.spec || (echo [!] PyInstaller failed & pause & exit /b 1)

echo [4/4] Done.
echo.
echo   Output: %cd%\dist\PredictionPerkHUD.exe
echo   First run creates config.json next to the EXE.
echo.
call .venv\Scripts\deactivate.bat
pause
