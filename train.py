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
 
NUM_COLS = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CAT_COLS = ["neighbourhood_cleansed", "property_type", "room_type"]
 
def prepare_data(df: pd.DataFrame):
    df = df.dropna(subset=["price"]).copy()
    train_df = df[df["snapshot_date"] == "2026-03-21"].copy()
    test_df = df[df["snapshot_date"] == "2026-06-19"].copy()
 
    upper_bound = train_df["price"].quantile(0.99)
    train_df = train_df[(train_df["price"] > 0) & (train_df["price"] <= upper_bound)]
    test_df = test_df[(test_df["price"] > 0) & (test_df["price"] <= upper_bound)]
 
    X_train = train_df[NUM_COLS + CAT_COLS]
    y_train = train_df["price"]
    X_test = test_df[NUM_COLS + CAT_COLS]
    y_test = test_df["price"]
    return X_train, y_train, X_test, y_test
 
def build_pipeline(n_estimators: int = 100, random_state: int = 42) -> Pipeline:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUM_COLS),
            ("cat", categorical_transformer, CAT_COLS)
        ]
    )
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        ))
    ])
 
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
 
    X_train, y_train, X_test, y_test = prepare_data(df)
    model_pipeline = build_pipeline()
 
    print("Обучаем модель...")
    model_pipeline.fit(X_train, y_train)
 
    y_pred = model_pipeline.predict(X_test)
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.2f}")
    print(f"R2:   {r2_score(y_test, y_pred):.4f}")
 
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model_pipeline, f)
 
    print(f"Модель успешно сохранена в {model_path}")
 
if __name__ == "__main__":
    main()