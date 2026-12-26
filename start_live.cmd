@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv. Follow the installation steps in README.md.
    popd
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m chessvision live %*
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
