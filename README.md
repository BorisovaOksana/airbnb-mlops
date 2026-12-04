# airbnb-mlops
Курсовой проект по ML/DLOps

Данные: Inside Airbnb (`mlops26-course-bucket`, `prepared/listings.csv`).
Задача семинара: чтение CSV из S3 с локальным fallback.

## Настройка окружения и запуск

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
conda install jupyterlab ipykernel pandas boto3 -y
python -m ipykernel install --user --name mlops26
jupyter lab
```

## Переменные окружения для доступа к S3
Перед запуском задаем переменные окружения (или используем локальный файл `secretkeys.py`, исключённый из Git):
* `AWS_ACCESS_KEY_ID`
* `AWS_SECRET_ACCESS_KEY`
* `AWS_DEFAULT_REGION` (значение: `ru-central1`)
* `S3_ENDPOINT_URL` (значение: `https://storage.yandexcloud.net`)
