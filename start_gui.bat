@echo off
setlocal
cd /d "%~dp0"
set "FOUND="
set "SAVED="

rem 1. the Python that the notebook wrote down
if exist python_path.txt set /p SAVED=<python_path.txt
if defined SAVED call :try "%SAVED%"
rem 2. an active or installed Anaconda, Miniconda or Miniforge
if defined CONDA_PREFIX call :try "%CONDA_PREFIX%\python.exe"
for %%D in ("%USERPROFILE%" "%LOCALAPPDATA%" "%ProgramData%" "C:" "D:" "D:\jupyter" "E:") do for %%N in (anaconda3 miniconda3 miniforge3 Anaconda Anaconda3) do call :try "%%~D\%%N\python.exe"
rem 3. Python from python.org
for /d %%P in ("%LOCALAPPDATA%\Programs\Python\Python3*") do call :try "%%~P\python.exe"
for /d %%P in ("%ProgramFiles%\Python3*") do call :try "%%~P\python.exe"
for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do call :try "%%P"
rem 4. whatever is on the path; the Microsoft Store placeholder fails the test and is skipped
for /f "delims=" %%P in ('where python 2^>nul') do call :try "%%P"

if not defined FOUND goto none
echo Using %FOUND%
for %%I in ("%FOUND%") do set "PATH=%%~dpI;%%~dpILibrary\bin;%%~dpIScripts;%PATH%"
"%FOUND%" -c "import numpy, scipy, tifffile, matplotlib, pandas, PIL" 2>nul
if errorlevel 1 "%FOUND%" -m pip install -r requirements.txt
"%FOUND%" -m aspirin_indexing.gui %*
pause
exit /b

:try
if defined FOUND exit /b
if not exist "%~1" exit /b
"%~1" -c "import sys; sys.exit(sys.version_info[0] != 3)" >nul 2>nul
if errorlevel 1 exit /b
set "FOUND=%~1"
exit /b

:none
echo No Python was found in the usual places.
echo Open aspirin_crystal_indexing.ipynb in Jupyter and run its last cell. It opens the window,
echo and this file will work from then on.
pause
exit /b 1
