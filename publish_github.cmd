@echo off
rem ============================================================================
rem  Publish TPU Launcher to a new PRIVATE GitHub repository "TPU_Launcher".
rem  Needs Git for Windows and the GitHub CLI (gh). Safe to run again: it only
rem  commits new changes and pushes them.
rem ============================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

where git >nul 2>&1 || (echo Git for Windows is not installed: https://git-scm.com/download/win & goto :fail)
where gh  >nul 2>&1 || (echo GitHub CLI is not installed. Install it with:  winget install --id GitHub.cli  then reopen this window. & goto :fail)

rem --- Sign in to GitHub (opens the browser the first time) ---------------------
gh auth status >nul 2>&1
if errorlevel 1 (
    echo Signing in to GitHub...
    gh auth login --hostname github.com --git-protocol https --web || goto :fail
)
gh auth setup-git >nul 2>&1

rem --- Local repository ----------------------------------------------------------
if not exist ".git" (
    git init -b main || goto :fail
)

rem Use the GitHub account for commit identity if none is configured.
git config user.name >nul 2>&1
if errorlevel 1 (
    for /f "delims=" %%L in ('gh api user --jq .login') do set GH_LOGIN=%%L
    for /f "delims=" %%I in ('gh api user --jq .id') do set GH_ID=%%I
    git config user.name "!GH_LOGIN!"
    git config user.email "!GH_ID!+!GH_LOGIN!@users.noreply.github.com"
)

git add -A || goto :fail
echo.
echo Files that will be committed:
git status --short
echo.
git diff --cached --quiet
if errorlevel 1 (
    git commit -m "TPU Launcher: portable Coral USB Accelerator bridge for Windows" || goto :fail
) else (
    echo Nothing new to commit.
)

rem --- GitHub repository ---------------------------------------------------------
git remote get-url origin >nul 2>&1
if errorlevel 1 (
    gh repo view TPU_Launcher >nul 2>&1
    if not errorlevel 1 (
        echo A repository named TPU_Launcher already exists on your account.
        echo Connecting to it instead of creating a new one.
        for /f "delims=" %%U in ('gh repo view TPU_Launcher --json url --jq .url') do git remote add origin "%%U.git"
        git push -u origin main || goto :fail
    ) else (
        gh repo create TPU_Launcher --private --source . --remote origin --push ^
            --description "Portable Windows bridge for the Google Coral USB Accelerator (Edge TPU), written in Rust. Local HTTP API, live LED-status GUI, one-click setup." ^
            || goto :fail
        gh repo edit --add-topic rust,edge-tpu,google-coral,tensorflow-lite,tflite,windows,usb,egui,axum,machine-learning,inference >nul 2>&1
    )
) else (
    git push -u origin main || goto :fail
)

echo.
echo Done. Your private repository:
gh repo view TPU_Launcher --json url --jq .url
goto :end

:fail
echo.
echo FAILED - see the messages above.
:end
echo.
pause
