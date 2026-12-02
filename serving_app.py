from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "customer_churn_model.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"


# Load model and metadata
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

if not METADATA_PATH.exists():
    raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

THRESHOLD = float(metadata["threshold"])


app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0.0"
)


# Input validation
class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    tenure: int = Field(ge=0, le=100)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": metadata.get(
            "model_name",
            "Balanced Logistic Regression"
        )
    }


@app.post("/predict")
def predict_churn(customer: CustomerInput):
    try:
        input_data = pd.DataFrame(
            [customer.model_dump()]
        )

        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        prediction = int(probability >= THRESHOLD)

        return {
            "churn_probability": round(probability, 4),
            "predicted_churn": prediction,
            "prediction_label": (
                "Churn" if prediction == 1 else "No Churn"
            ),
            "classification_threshold": THRESHOLD
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
