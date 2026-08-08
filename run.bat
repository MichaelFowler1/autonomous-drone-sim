@echo off
cd /d "%~dp0"
title Autonomous exploring drone

echo ==================================================
echo    Autonomous exploring drone
echo ==================================================
echo.

REM The project needs a Python that has pybullet. The `py` launcher picks the
REM newest interpreter on the machine, which has no wheel for it, so use the
REM venv built for this project and fall back to a PATH python only if that
REM venv is missing.
set "PY=%USERPROFILE%\.venvs\drone_ai\Scripts\python.exe"
if exist "%PY%" goto have_py

echo  [!] Project venv not found at:
echo      %PY%
echo.
echo      Create it once with:
echo          py -3.9 -m venv "%USERPROFILE%\.venvs\drone_ai"
echo          "%USERPROFILE%\.venvs\drone_ai\Scripts\python.exe" -m pip install -r requirements.txt
echo.
where python >nul 2>nul
if errorlevel 1 goto no_python
echo      Trying the python on PATH instead...
set "PY=python"
goto have_py

:no_python
echo  [!] No python on PATH either. Install Python 3.9-3.12 and re-run.
echo.
pause
exit /b 1

:have_py
echo  Python:
"%PY%" --version
echo.

echo  Checking the command model...
"%PY%" -c "import commander, config as C; b=commander.make_llm(); print('    ' + (b.name if b.enabled else 'keyword parser (offline) -- Ollama not ready'))"
echo.

echo  ---------------------------------------------------------
echo   TYPE COMMANDS IN THIS WINDOW while the drone is flying:
echo.
echo      explore            go to 12 -7        orbit 6
echo      climb to 5 metres  status             what do you see
echo      stop               come home          land
echo.
echo   Or describe where to go, and it finds it with the camera:
echo.
echo      go to the blue building      fly over to that tree
echo.
echo      quit
echo  ---------------------------------------------------------
echo.

"%PY%" main.py --auto

echo.
echo  Simulation ended.
pause
