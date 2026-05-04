from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

app = FastAPI()

# Load model
model = joblib.load("models/best_model.pkl")

# Input schema with validation
class InputData(BaseModel):
    animal_weight_kg: float = Field(..., ge=1, le=200)
    condition_severity: int = Field(..., ge=1, le=10)
    treatment_type_index: int = Field(..., ge=1, le=4)
    animal_age_years: float = Field(..., ge=0.5, le=20)

# Health check
@app.get("/status")
def status():
    return {"status": "healthy", "model_loaded": True}

# Prediction endpoint
@app.post("/score")
def score(data: InputData):
    features = np.array([[ 
        data.animal_weight_kg,
        data.condition_severity,
        data.treatment_type_index,
        data.animal_age_years
    ]])
    
    prediction = model.predict(features)[0]
    return {"prediction": float(prediction)}