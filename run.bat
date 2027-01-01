@echo off
echo ========================================================
echo  WildfireIQ - Launching Streamlit Intelligence Platform
echo ========================================================

if exist "%~dp0venv\Scripts\activate.bat" (
    call "%~dp0venv\Scripts\activate.bat"
    python -m streamlit run app.py
) else (
    streamlit run app.py
)
pause
