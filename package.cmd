@echo off
rem Runs scripts\package.ps1 without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\package.ps1" %*
if errorlevel 1 (echo. & echo FAILED - see messages above.) else (echo. & echo Done.)
pause
