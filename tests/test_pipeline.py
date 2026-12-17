import pickle
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
 
import app as api_app
from train import NUM_COLS, CAT_COLS, prepare_data, build_pipeline
 
@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "snapshot_date": [
            "2026-03-21", "2026-03-21", "2026-03-21", "2026-03-21",
            "2026-06-19", "2026-06-19"
        ],
        "price": [100.0, 150.0, 200.0, np.nan, 120.0, -10.0],
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.50, 51.51],
        "longitude": [-0.12, -0.13, -0.14, -0.15, -0.12, -0.13],
        "accommodates": [2, 4, 2, 2, 2, 2],
        "bathrooms": [1.0, 2.0, np.nan, 1.0, 1.0, 1.0],
        "bedrooms": [1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
        "beds": [1.0, 2.0, 2.0, 1.0, 1.0, 1.0],
        "minimum_nights": [1, 2, 3, 1, 2, 1],
        "neighbourhood_cleansed": ["Westminster", "Camden", "Westminster", "Soho", "Camden", "Soho"],
        "property_type": ["Entire rental unit", "Entire home", "Private room", "Entire home", "Entire rental unit", "Private room"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Entire home/apt", "Entire home/apt", "Private room"],
    })
 
def test_prepare_data(sample_df):
    X_train, y_train, X_test, y_test = prepare_data(sample_df)
    assert len(X_train) == 2
    assert len(y_train) == 2
    assert len(X_test) == 1
    assert len(y_test) == 1
    assert list(X_train.columns) == NUM_COLS + CAT_COLS
 
def test_pipeline_fit_and_predict(sample_df):
    X_train, y_train, X_test, _ = prepare_data(sample_df)
    pipeline = build_pipeline(n_estimators=5, random_state=42)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    assert len(preds) == len(X_test)
    assert preds[0] > 0
 
def test_pipeline_save_and_load(sample_df, tmp_path):
    X_train, y_train, X_test, _ = prepare_data(sample_df)
    pipeline = build_pipeline(n_estimators=5, random_state=42)
    pipeline.fit(X_train, y_train)
    expected_preds = pipeline.predict(X_test)
 
    model_file = tmp_path / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(pipeline, f)
 
    with open(model_file, "rb") as f:
        loaded_pipeline = pickle.load(f)
 
    loaded_preds = loaded_pipeline.predict(X_test)
    assert np.allclose(expected_preds, loaded_preds)
 
def test_api_predict_endpoint(sample_df, tmp_path, monkeypatch):
    X_train, y_train, _, _ = prepare_data(sample_df)
    pipeline = build_pipeline(n_estimators=5, random_state=42)
    pipeline.fit(X_train, y_train)
 
    model_file = tmp_path / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(pipeline, f)
 
    monkeypatch.setattr(api_app, "MODEL_PATH", model_file)
 
    with TestClient(api_app.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_loaded"] is True
 
        payload = {
            "latitude": 51.5074,
            "longitude": -0.1278,
            "accommodates": 2,
            "bathrooms": 1.0,
            "bedrooms": 1.0,
            "beds": 1.0,
            "minimum_nights": 2,
            "neighbourhood_cleansed": "Westminster",
            "property_type": "Entire rental unit",
            "room_type": "Entire home/apt",
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "predicted_price" in data
        assert isinstance(data["predicted_price"], float)
        assert data["predicted_price"] > 0