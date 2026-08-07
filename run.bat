@echo off
cd /d "%~dp0"
title Autonomous exploring drone

echo ==================================================
echo    Autonomous exploring drone
echo ==================================================
echo.

set PY=
where py >nul 2>nul
if %errorlevel%==0 goto found_py
where python >nul 2>nul
if %errorlevel%==0 goto found_python
goto no_python

:found_py
set PY=py
goto have_py

:found_python
set PY=python
goto have_py

:no_python
echo  [!] Python was not found on this PC.
echo.
echo      Install Python 3.10 or newer from:
echo          https://www.python.org/downloads/
echo      During install, TICK the box "Add python.exe to PATH".
echo      Then run this file again.
echo.
pause
exit /b 1

:have_py
echo  [1/3] Python found:
%PY% --version
echo.

echo  [2/3] Installing dependencies (first run only, may take a minute)...
%PY% -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto pip_failed
echo        done.
echo.
goto launch

:pip_failed
echo.
echo  [!] Dependency install failed - see the messages above.
echo      Most common cause: no internet, or pip needs upgrading:
echo          %PY% -m pip install --upgrade pip
echo.
pause
exit /b 1

:launch
echo  [3/3] Launching. Three windows will open:
echo          - PyBullet 3D view
echo          - occupancy map (what the drone has figured out)
echo          - onboard camera (RGB + depth)
echo.
echo  ---------------------------------------------------------
echo   TYPE COMMANDS IN THIS WINDOW while the drone is flying:
echo.
echo      explore            go to 12 -7        orbit 6
echo      climb to 5 metres  status             what do you see
echo      stop               come home          land
echo      quit
echo  ---------------------------------------------------------
echo.

%PY% main.py --auto

echo.
echo  Simulation ended.
pause
