@echo off
rem Browser demo (original and rotation-resistant Neural A*). Double-click; stop with Ctrl+C or by closing this window.
rem Options: run_demo.bat --model rotation_resistant   |   run_demo.bat --map 63   |   run_demo.bat --port 8766
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
set ACT=%USERPROFILE%\anaconda3\Scripts\activate.bat
if not exist "%ACT%" set ACT=%USERPROFILE%\miniconda3\Scripts\activate.bat
call "%ACT%" nastar
if errorlevel 1 (echo Could not activate the conda env "nastar". & pause & exit /b 1)
python scripts\demo.py %*
pause
