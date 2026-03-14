from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os
import json
from src.data_preprocessing import clean_features

app = FastAPI()

# Base directory (project root)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# File paths

model_path = os.path.join(BASE_DIR, "models", "fraud_detection_random_forest.pkl")
feature_path = os.path.join(BASE_DIR, "models", "feature_columns.pkl")
threshold_path = os.path.join(BASE_DIR, "models", "threshold.json")


# Load artifacts once at startup

model = joblib.load(model_path)
feature_columns = joblib.load(feature_path)

with open(threshold_path, "r") as f:
    threshold_data = json.load(f)

threshold = threshold_data["threshold"]

# Input Schema (RAW features)

class Transaction(BaseModel):
    amount: float
    step: int
    age: str
    gender: str
    category: str
    merchant: str


# Health Check

@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


# Prediction Endpoint

@app.post("/predict")
def predict(data: Transaction):

    # Convert to DataFrame
    input_df = pd.DataFrame([data.dict()])

    # Apply preprocessing (encoding etc.)
    input_df = clean_features(input_df)

    # Align with training columns
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Predict probability
    prob = model.predict_proba(input_df)[0][1]

    # Apply threshold
    prediction = 1 if prob >= threshold else 0

    return {
        "probability": float(prob),
        "threshold": float(threshold),
        "prediction": int(prediction)
    }