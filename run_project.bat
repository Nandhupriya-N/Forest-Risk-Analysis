@echo off
if exist "%~dp0venv\Scripts\activate.bat" (
    call "%~dp0venv\Scripts\activate.bat"
    python -m streamlit run app.py
) else (
    streamlit run app.py
)
