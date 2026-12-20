import os
import pickle
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/model.pkl")

class ListingFeatures(BaseModel):
    accommodates: float
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    latitude: float
    longitude: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def create_app(model_path: str | None = None) -> FastAPI:
    app = FastAPI(title="Airbnb Price Prediction API")
    path = model_path or MODEL_PATH
    model = load_model(path)

    @app.get("/")
    def read_root():
        return {"message": "Airbnb Price Prediction API is running"}

    @app.post("/predict")
    def predict_price(features: ListingFeatures):
        try:
            input_df = pd.DataFrame([features.model_dump()])
            input_df["lat"] = (input_df["latitude"] // 0.25 * 0.25).round(2)
            input_df["lon"] = (input_df["longitude"] // 0.25 * 0.25).round(2)
            input_df["bath_per_bed"] = input_df["bathrooms"] / input_df["bedrooms"].clip(lower=0.5)
            input_df["bed_per_accommodate"] = input_df["beds"] / input_df["accommodates"].clip(lower=1)
            input_df["rooms"] = input_df["bedrooms"] + input_df["bathrooms"]
            input_df["accommodates_squared"] = input_df["accommodates"] ** 2
            input_df = input_df.drop(columns=[c for c in ["latitude", "longitude"] if c in input_df.columns])
            prediction_log = model.predict(input_df)[0]
            prediction = float(np.expm1(prediction_log))
            return {"predicted_price": round(prediction, 2)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app


if os.getenv("SKIP_MODEL_LOAD", "0") != "1":
    app = create_app()
