# MLOps. Homework 1.

**Author:** Golubev M
**Data:** Inside Airbnb

## Task

1. Create a repository;
2. Train the model;
3. Reproducibility: sklearn Pipeline;
4. Docker Batch;
5. Docker API & Docker Compose.

# MLOps. Homework 2.

## MLflow (ДЗ2).

## Тесты (ДЗ2)ъ

pytest -v - 11 тестов

## CI (ДЗ2)

.github/workflows/tests.yml в корне репозитория: push и pull_request, Python 3.12, pip install -r requirements.txt, pytest -v.

## Streamlit (ДЗ2)

Команда для запуска: streamlit run streamlit_app.py

Открывается на http://localhost:8501. Две вкладки:

1) Анализ CSV - загрузка CSV с предсказаниями. Показывает число объектов, статистики, гистограмму и scatter. При загрузке второго CSV — сравнение базовой и новой выборок (статистики, наложение распределений, boxplot).
2) Предсказание - форма ввода признаков и предсказание цены (использует model.pkl).
