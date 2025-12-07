python -m venv venv
call venv\Scripts\activate
@echo off
echo Установка зависимостей из requirements.txt...
pip install -r requirements.txt
echo Зависимости установлены!
streamlit run app.py
pause