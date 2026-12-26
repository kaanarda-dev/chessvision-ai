@echo off
rem Opens the engine analysis page. Capture and analysis stay off until you start them.
call "%~dp0start_live.cmd" --page 6 %*
exit /b %errorlevel%
