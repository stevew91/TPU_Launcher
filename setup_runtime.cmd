@echo off
rem Runs scripts\setup_runtime.ps1 without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_runtime.ps1" %*
if errorlevel 1 (echo. & echo FAILED - see messages above.) else (echo. & echo Done.)
pause
