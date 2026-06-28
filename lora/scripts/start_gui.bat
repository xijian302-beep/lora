@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "REPO_ROOT=%SCRIPT_DIR%.."

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%start_gui.ps1"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
  echo.
  echo LoraOneRoad GUI launcher exited with code %EXIT_CODE%.
  pause
)

exit /b %EXIT_CODE%
