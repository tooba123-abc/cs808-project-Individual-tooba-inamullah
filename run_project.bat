@echo off
REM Double-click this file (Windows) to run the whole project:
REM install packages -> prepare -> train -> tests -> open the dashboard.
cd /d "%~dp0"
echo Project folder: %CD%
echo.

set "PY="
REM 1) Python that comes with Anaconda / Miniconda (the one Jupyter uses)
for %%P in ("%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\Anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%LOCALAPPDATA%\anaconda3\python.exe" "%LOCALAPPDATA%\miniconda3\python.exe" "%PROGRAMDATA%\anaconda3\python.exe" "%PROGRAMDATA%\Anaconda3\python.exe" "%PROGRAMDATA%\miniconda3\python.exe" "C:\anaconda3\python.exe" "C:\Anaconda3\python.exe") do (
  if not defined PY if exist %%P set "PY=%%~P"
)
REM 2) the Windows "py" launcher
if not defined PY (
  py -3 --version >nul 2>nul && set "PY=py -3"
)
REM 3) "python" on PATH (checked by really running it, not the Microsoft Store shortcut)
if not defined PY (
  python --version >nul 2>nul && set "PY=python"
)
if not defined PY goto :nopython

echo Using Python: %PY%
"%PY%" --version 2>nul || %PY% --version
echo.

echo === 1/5 Installing packages (first time takes a few minutes) ===
call :run -m pip install -r requirements.txt || goto :error
echo === 2/5 Preparing data ===
call :run src/prepare.py || goto :error
echo === 3/5 Training models ===
call :run src/train.py || goto :error
echo === 4/5 Running tests ===
call :run -m pytest || goto :error
echo === 5/5 Opening the dashboard in your browser (close this window to stop it) ===
call :run -m streamlit run app.py
pause
exit /b 0

:run
if "%PY%"=="py -3" (py -3 %*) else if "%PY%"=="python" (python %*) else ("%PY%" %*)
exit /b %errorlevel%

:nopython
echo Python was not found automatically.
echo Open "Anaconda Prompt" from the Start menu, go to this folder and run:
echo     python -m pip install -r requirements.txt
echo     python src/prepare.py
echo     python src/train.py
echo     python -m pytest
echo     python -m streamlit run app.py
pause
exit /b 1

:error
echo.
echo Something failed. Take a screenshot of this window and send it.
pause
exit /b 1
