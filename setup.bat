@echo off
echo ========================================================
echo  WildfireIQ - Environment Setup & Installation
echo ========================================================

python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo Setup completed successfully!
echo To run the automated pipeline: python run_pipeline.py
echo To launch the Streamlit dashboard: run.bat
pause
