@echo off
rem Rotation experiment with Model A (checkpoint released with the paper): configurations, A*, Neural A*, analysis.
rem Double-click, or run from any prompt. Needs the conda env "nastar" (see rotation_experiment\README.md).
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
set LOG=rotation_experiment\results\model_A.log
set ACT=%USERPROFILE%\anaconda3\Scripts\activate.bat
if not exist "%ACT%" set ACT=%USERPROFILE%\miniconda3\Scripts\activate.bat
call "%ACT%" nastar
if errorlevel 1 (echo Could not activate the conda env "nastar". & pause & exit /b 1)
echo [%date% %time%] start >> %LOG%
if not exist rotation_experiment\results\configurations.csv (
  echo Configurations ...
  python rotation_experiment\make_configs.py --seed 0 >> %LOG% 2>&1
  if errorlevel 1 goto fail
)
echo Classical A* (resumes if already done) ...
python rotation_experiment\run.py --planner astar >> %LOG% 2>&1
if errorlevel 1 goto fail
echo Model A: smoke test (50 configurations x 4 rotations) ...
python rotation_experiment\run.py --planner neural --limit 50 --out rotation_experiment\results\neural_A_smoke.csv --overwrite >> %LOG% 2>&1
if errorlevel 1 goto fail
python -c "import json,sys; j=json.load(open('rotation_experiment/results/neural_A_smoke.json')); print('smoke A: checked', j['checked'], 'mismatches', len(j['check_mismatch']), 'no_path', len(j['no_path'])); sys.exit(1 if j['no_path'] or len(j['check_mismatch']) > 2 else 0)" >> %LOG% 2>&1
if errorlevel 1 goto fail
echo Model A: 10 000 configurations x 4 rotations (resumes if interrupted) ...
python rotation_experiment\run.py --planner neural >> %LOG% 2>&1
if errorlevel 1 goto fail
echo Model A: analysis (all maps, then test maps only) ...
python rotation_experiment\analysis.py >> %LOG% 2>&1
if errorlevel 1 goto fail
python rotation_experiment\analysis.py --splits test >> %LOG% 2>&1
if errorlevel 1 goto fail
echo [%date% %time%] done >> %LOG%
echo Done. See %LOG%
pause
exit /b 0

:fail
echo [%date% %time%] FAILED >> %LOG%
echo FAILED - see %LOG%
pause
exit /b 1
