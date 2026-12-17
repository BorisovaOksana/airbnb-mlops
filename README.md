# Airbnb MLOps

Курсовой проект по ML/DLOps по предсказанию стоимости аренды жилья Airbnb.
Данные: Inside Airbnb (`mlops26-course-bucket`, `prepared/listings.csv`).

## Структура репозитория
* `01_read_data.ipynb` — чтение данных из S3 с локальным fallback.
* `01_training.ipynb` — разведочный анализ, обработка признаков, обучение модели и расчёт метрик.
* `02_pipeline.ipynb` — сборка единого `sklearn.pipeline.Pipeline` и сохранение в `model.pkl`.
* `train.py` / `Dockerfile.train` — batch-обучение модели в Docker и сохранение артефакта в volume.
* `app.py` / `Dockerfile.api` — REST API сервис предсказаний на FastAPI.
* `compose.yaml` — оркестрация контейнеров `train` и `api` с общим volume `model_data`.

## Настройка локального окружения (для ноутбуков)
```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
conda install jupyterlab ipykernel pandas boto3 scikit-learn -y
python -m ipykernel install --user --name mlops26
jupyter lab
```

## Переменные окружения для доступа к S3
Перед запуском создайте файл `.env` (исключён из Git) или задайте переменные окружения:
* `AWS_ACCESS_KEY_ID`
* `AWS_SECRET_ACCESS_KEY`
* `AWS_DEFAULT_REGION` (по умолчанию `ru-central1`)
* `S3_ENDPOINT_URL` (по умолчанию `https://storage.yandexcloud.net`)

## Запуск сервиса в Docker Compose
```bash
docker compose up --build
```
Сервис `train` обучит модель и сохранит `/app/models/model.pkl` в общий volume, после чего запустится сервис `api` на порту `8000`.

## Проверка работы API
Проверка статуса сервиса:
```bash
curl http://localhost:8000/health
```

Пример запроса на предсказание цены (`POST /predict`):
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5074,
    "longitude": -0.1278,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
``` 
## Эксперименты, тестирование и CI (ДЗ2)
* `03_mlflow.ipynb` — логирование экспериментов, гиперпараметров, метрик и артефактов моделей в MLflow.
* `tests/test_pipeline.py` — модульные и API-тесты (`pytest`).
* `.github/workflows/tests.yml` — автоматический запуск тестов в GitHub Actions при push и pull request.
* `streamlit_app.py` — интерактивный веб-интерфейс для расчёта стоимости аренды и сравнения распределений предсказаний на базовой и новой выборках.
 
### Запуск тестов локально
```bash
python -m pytest -v
```
 
### Запуск Streamlit-приложения
```bash
streamlit run streamlit_app.py
```