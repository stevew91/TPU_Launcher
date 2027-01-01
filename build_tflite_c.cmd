@echo off
rem Runs scripts\build_tflite_c.ps1 without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_tflite_c.ps1" %*
if errorlevel 1 (echo. & echo FAILED - see messages above.) else (echo. & echo Done.)
pause
