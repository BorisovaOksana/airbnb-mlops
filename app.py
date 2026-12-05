import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_DIR", "/app/models")) / "model.pkl"
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Файл модели не найден: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    yield


app = FastAPI(title="Airbnb Price Prediction API", lifespan=lifespan)


class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: ListingFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="модель не загружена")
    df = pd.DataFrame([features.model_dump()])
    prediction = float(model.predict(df)[0])
    return {"predicted_price": round(prediction, 2)}
