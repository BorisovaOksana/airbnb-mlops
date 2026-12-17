import os
import boto3
import numpy as np
import pandas as pd
import streamlit as st
from train import NUM_COLS, CAT_COLS, prepare_data, build_pipeline
 
st.set_page_config(page_title="Airbnb Price Predictor", layout="wide")
st.title("Airbnb London — Прогноз стоимости аренды и мониторинг выборок")
 
@st.cache_data(show_spinner="Загружаем данные из S3...")
def load_dataset():
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    region_name = os.getenv("AWS_DEFAULT_REGION", "ru-central1")
 
    try:
        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region_name,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        )
        response = s3.get_object(Bucket=bucket, Key=key)
        return pd.read_csv(response["Body"]), "Yandex Object Storage (S3)"
    except Exception:
        rng = np.random.default_rng(42)
        n = 400
        dates = np.where(np.arange(n) < 200, "2026-03-21", "2026-06-19")
        accommodates = rng.integers(1, 7, size=n)
        room_types = rng.choice(["Entire home/apt", "Private room", "Shared room"], size=n)
        neighbourhoods = rng.choice(["Westminster", "Camden", "Kensington and Chelsea", "Tower Hamlets", "Hackney"], size=n)
        base_price = 55 + accommodates * 38 + np.where(room_types == "Entire home/apt", 70, 0) + rng.normal(0, 20, size=n)
        demo_df = pd.DataFrame({
            "snapshot_date": dates,
            "price": np.clip(base_price, 25, 800),
            "latitude": rng.uniform(51.48, 51.55, size=n),
            "longitude": rng.uniform(-0.20, -0.05, size=n),
            "accommodates": accommodates,
            "bathrooms": rng.choice([1.0, 1.5, 2.0], size=n),
            "bedrooms": np.maximum(1, accommodates // 2),
            "beds": accommodates,
            "minimum_nights": rng.choice([1, 2, 3, 5], size=n),
            "neighbourhood_cleansed": neighbourhoods,
            "property_type": rng.choice(["Entire rental unit", "Entire home", "Private room in home"], size=n),
            "room_type": room_types,
        })
        return demo_df, "Демонстрационный набор (без ключей S3)"
 
@st.cache_resource(show_spinner="Обучаем модель на базовой выборке (2026-03-21)...")
def train_model(df: pd.DataFrame):
    X_train, y_train, X_test, y_test = prepare_data(df)
    model = build_pipeline(n_estimators=80, random_state=42)
    model.fit(X_train, y_train)
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)
    return model, X_train, y_train, X_test, y_test, train_preds, test_preds
 
df, data_source = load_dataset()
model, X_train, y_train, X_test, y_test, train_preds, test_preds = train_model(df)
 
st.caption(f"Источник данных: **{data_source}** | Базовая выборка (train, 2026-03-21): **{len(X_train)}** строк | Новая выборка (val, 2026-06-19): **{len(X_test)}** строк")
 
tab1, tab2 = st.tabs(["Калькулятор цены аренды", "Сравнение выборок и графики"])
 
with tab1:
    st.subheader("Расчёт стоимости ночи по параметрам жилья")
    col1, col2, col3 = st.columns(3)
 
    with col1:
        neighbourhood = st.selectbox("Район (neighbourhood_cleansed)", sorted(df["neighbourhood_cleansed"].dropna().unique()))
        property_type = st.selectbox("Тип объекта (property_type)", sorted(df["property_type"].dropna().unique()))
        room_type = st.selectbox("Тип комнаты (room_type)", sorted(df["room_type"].dropna().unique()))
 
    with col2:
        accommodates = st.slider("Количество гостей (accommodates)", 1, 12, 2)
        bedrooms = st.number_input("Спальни (bedrooms)", min_value=0.0, max_value=10.0, value=1.0, step=1.0)
        beds = st.number_input("Кровати (beds)", min_value=1.0, max_value=12.0, value=1.0, step=1.0)
 
    with col3:
        bathrooms = st.number_input("Ванные комнаты (bathrooms)", min_value=0.5, max_value=8.0, value=1.0, step=0.5)
        minimum_nights = st.number_input("Минимум ночей (minimum_nights)", min_value=1, max_value=30, value=2, step=1)
        latitude = st.number_input("Широта (latitude)", value=51.5074, format="%.4f")
        longitude = st.number_input("Долгота (longitude)", value=-0.1278, format="%.4f")
 
    input_df = pd.DataFrame([{
        "latitude": latitude,
        "longitude": longitude,
        "accommodates": accommodates,
        "bathrooms": bathrooms,
        "bedrooms": bedrooms,
        "beds": beds,
        "minimum_nights": minimum_nights,
        "neighbourhood_cleansed": neighbourhood,
        "property_type": property_type,
        "room_type": room_type,
    }])
 
    predicted_price = float(model.predict(input_df)[0])
    st.success(f"Предсказанная стоимость аренды: **${predicted_price:.2f}** за ночь")
 
with tab2:
    st.subheader("Сравнение базовой (март) и новой (июнь) выборок по предсказаниям модели")
 
    f_col1, f_col2 = st.columns(2)
    selected_rooms = f_col1.multiselect(
        "Фильтр по типу комнаты (room_type)",
        options=sorted(X_train["room_type"].unique()),
        default=sorted(X_train["room_type"].unique())
    )
    top_neighbourhoods = X_train["neighbourhood_cleansed"].value_counts().head(10).index.tolist()
    selected_neigh = f_col2.multiselect(
        "Фильтр по районам (топ-10 по числу объявлений)",
        options=sorted(X_train["neighbourhood_cleansed"].unique()),
        default=top_neighbourhoods
    )
 
    train_eval = X_train.copy()
    train_eval["predicted_price"] = train_preds
    train_eval["sample"] = "1. Базовая (2026-03-21)"
 
    test_eval = X_test.copy()
    test_eval["predicted_price"] = test_preds
    test_eval["sample"] = "2. Новая (2026-06-19)"
 
    combined = pd.concat([train_eval, test_eval], ignore_index=True)
    if selected_rooms:
        combined = combined[combined["room_type"].isin(selected_rooms)]
    if selected_neigh:
        combined = combined[combined["neighbourhood_cleansed"].isin(selected_neigh)]
 
    summary = combined.groupby("sample")["predicted_price"].agg(
        Количество="count",
        Средняя_цена="mean",
        Медиана="median",
        Стд_отклонение="std"
    ).round(2)
    st.dataframe(summary, use_container_width=True)
 
    st.markdown("**Распределение предсказанных цен по корзинам (гистограмма сравнения выборок):**")
    bins = [0, 75, 125, 175, 250, 350, 500, 2000]
    labels = ["0-75", "75-125", "125-175", "175-250", "250-350", "350-500", "500+"]
    combined["price_bucket"] = pd.cut(combined["predicted_price"], bins=bins, labels=labels)
    hist_df = combined.groupby(["price_bucket", "sample"], observed=False).size().unstack(fill_value=0)
    st.bar_chart(hist_df)
 
    st.markdown("**Средняя предсказанная цена по типам комнат (сравнение базовой и новой выборок):**")
    room_chart = combined.groupby(["room_type", "sample"])["predicted_price"].mean().unstack(fill_value=0)
    st.bar_chart(room_chart)