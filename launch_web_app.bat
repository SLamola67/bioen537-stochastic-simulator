@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%USERPROFILE%\tellurium-env\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Could not find the Python interpreter at:
    echo %PYTHON%
    echo Open check_web_setup.py in Spyder to see the Python path, then edit this file.
    pause
    exit /b 1
)
"%PYTHON%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo Streamlit is not installed in this Python environment.
    echo Run the following command in Windows Command Prompt:
    echo "%PYTHON%" -m pip install "streamlit>=1.44,^<2"
    pause
    exit /b 1
)
echo Starting BioSim in your web browser...
echo To stop the server later, press Ctrl+C in this window.
"%PYTHON%" -m streamlit run app.py
if errorlevel 1 pause
