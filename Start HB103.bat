@echo off
setlocal
set "ROOT=%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%Start-HB103.ps1"
if errorlevel 1 (
  echo.
  echo HB103 start failed.
  pause
  exit /b 1
)

exit /b 0
