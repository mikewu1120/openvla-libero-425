@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "VLA_PY=D:\openvla425-runtime\venv\Scripts\python.exe"
if not exist "%VLA_PY%" set "VLA_PY=%CD%\.venv\Scripts\python.exe"
if not exist "%VLA_PY%" goto missing_python
set "TF_CPP_MIN_LOG_LEVEL=2"
set "USE_TF=0"
if /i "%~1"=="--check" goto check
if not "%~1"=="" goto usage
"%VLA_PY%" -u template_study\run.py
if errorlevel 1 goto failed
"%VLA_PY%" -u template_study\design.py --analyze
if errorlevel 1 goto failed
"%VLA_PY%" -u template_study\report.py
if errorlevel 1 goto failed
echo Completed. See template_study\analysis for the paired comparison.
pause
exit /b 0

:check
"%VLA_PY%" -B template_study\run.py --dry-run
exit /b %errorlevel%

:missing_python
echo The project Python environment was not found. See intent_study\WINDOWS.md.
goto failed

:usage
echo Run without arguments for the full experiment, or use --check for a CPU-only preview.
exit /b 2

:failed
echo Experiment did not finish. Review the error above before resuming.
pause
exit /b 1
