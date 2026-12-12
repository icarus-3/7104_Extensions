@echo off
setlocal
pushd "%~dp0"
where wsl.exe >nul 2>&1
if errorlevel 1 (
  echo Windows needs WSL 2 with Ubuntu 24.04 x86-64. See START_HERE.txt.
  set "status=1"
  goto finish
)
wsl.exe -d Ubuntu -- true >nul 2>&1
if errorlevel 1 (
  wsl.exe -d Ubuntu-24.04 -- bash ./reproduce.sh %*
) else (
  wsl.exe -d Ubuntu -- bash ./reproduce.sh %*
)
set "status=%errorlevel%"
if not "%status%"=="0" echo See START_HERE.txt and the run log. For a custom distro name run bash reproduce.sh from its shell.
:finish
popd
if not defined Q1_NOWAIT pause
exit /b %status%
