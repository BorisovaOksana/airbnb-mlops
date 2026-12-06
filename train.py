import os
import pickle
from pathlib import Path
import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def main():
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    region_name = os.getenv("AWS_DEFAULT_REGION", "ru-central1")
    model_dir = Path(os.getenv("MODEL_DIR", "/app/models"))
    model_path = model_dir / "model.pkl"

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name=region_name,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )

    print(f"Читаем данные из s3://{bucket}/{key}...")
    response = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(response["Body"])

    df = df.dropna(subset=["price"]).copy()
    train_df = df[df["snapshot_date"] == "2026-03-21"].copy()
    test_df = df[df["snapshot_date"] == "2026-06-19"].copy()

    upper_bound = train_df["price"].quantile(0.99)
    train_df = train_df[(train_df["price"] > 0) & (train_df["price"] <= upper_bound)]
    test_df = test_df[(test_df["price"] > 0) & (test_df["price"] <= upper_bound)]

    num_cols = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
    ]
    cat_cols = ["neighbourhood_cleansed", "property_type", "room_type"]

    X_train = train_df[num_cols + cat_cols]
    y_train = train_df["price"]
    X_test = test_df[num_cols + cat_cols]
    y_test = test_df["price"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols)
        ]
    )

    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    print("Обучаем модель...")
    model_pipeline.fit(X_train, y_train)

    y_pred = model_pipeline.predict(X_test)
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.2f}")
    print(f"R2:   {r2_score(y_test, y_pred):.4f}")

    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model_pipeline, f)

    print(f"модель сохранена в {model_path}")


if __name__ == "__main__":
    main()