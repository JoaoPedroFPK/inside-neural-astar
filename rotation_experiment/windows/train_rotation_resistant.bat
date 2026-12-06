@echo off
rem Rotation-resistant model (key C): train it with the authors' recipe on rotated data, run the rotation experiment, compare with the original model.
rem Double-click, or run from any prompt. Needs the conda env "nastar" (see rotation_experiment\README.md).
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
set LOG=rotation_experiment\results\rotation_resistant.log
set ACT=%USERPROFILE%\anaconda3\Scripts\activate.bat
if not exist "%ACT%" set ACT=%USERPROFILE%\miniconda3\Scripts\activate.bat
call "%ACT%" nastar
if errorlevel 1 (echo Could not activate the conda env "nastar". & pause & exit /b 1)
echo [%date% %time%] start >> %LOG%
if not exist rotation_experiment\results\neural_astar_rotation_experiment.csv (
  echo Original-model results missing: run run_model_A.bat first. & goto fail
)
if not exist rotation_experiment\data\mazes_032_moore_c8_rot4.npz (
  echo Building the rotated training data for Model C ...
  python rotation_experiment\rotated_dataset.py >> %LOG% 2>&1
  if errorlevel 1 goto fail
)
echo Training the rotation-resistant model (about 1 h on CPU; skipped if already trained) ...
python rotation_experiment\train.py --model C >> %LOG% 2>&1
if errorlevel 1 goto fail
echo Rotation-resistant model: smoke test (50 configurations x 4 rotations) ...
python rotation_experiment\run.py --planner neural --model C --limit 50 --out rotation_experiment\results\neural_C_smoke.csv --overwrite >> %LOG% 2>&1
if errorlevel 1 goto fail
python -c "import json,sys; j=json.load(open('rotation_experiment/results/neural_C_smoke.json')); print('smoke C: checked', j['checked'], 'mismatches', len(j['check_mismatch']), 'no_path', len(j['no_path'])); sys.exit(1 if j['no_path'] or len(j['check_mismatch']) > 2 else 0)" >> %LOG% 2>&1
if errorlevel 1 goto fail
echo Rotation-resistant model: 10 000 configurations x 4 rotations (resumes if interrupted) ...
python rotation_experiment\run.py --planner neural --model C >> %LOG% 2>&1
if errorlevel 1 goto fail
echo Rotation-resistant model: analysis (all maps, then test maps only) ...
python rotation_experiment\analysis.py --model C >> %LOG% 2>&1
if errorlevel 1 goto fail
python rotation_experiment\analysis.py --model C --splits test >> %LOG% 2>&1
if errorlevel 1 goto fail
echo Comparing the original and the rotation-resistant model (all maps, then test maps only) ...
python rotation_experiment\compare_models.py >> %LOG% 2>&1
if errorlevel 1 goto fail
python rotation_experiment\compare_models.py --splits test >> %LOG% 2>&1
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
