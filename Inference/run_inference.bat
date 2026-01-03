@echo off
REM Launcher script for run_inference.py with DLL path fix

REM Add conda Library\bin to PATH
set "CONDA_ENV=%~dp0.."
for %%i in ("%CONDA_ENV%") do set "CONDA_ENV=%%~fi"
set "PATH=%USERPROFILE%\miniconda3\envs\openCV_Set\Library\bin;%PATH%"

REM Run the Python script
python "%~dp0run_inference.py" %*
