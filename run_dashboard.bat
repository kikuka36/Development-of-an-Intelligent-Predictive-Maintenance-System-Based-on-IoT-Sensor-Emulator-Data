@echo off
cd /d "C:\Users\kikuk\OneDrive\Рабочий стол\HSE\3 курс\курсовая работа\Dev"
call .venv\Scripts\activate.bat
start http://localhost:8501
streamlit run streamlit_app.py