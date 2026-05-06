from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os
from src.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(title="Insurance Fraud Detection API")

# Load model and preprocessor
MODEL_PATH = 'models/model.joblib'
PREPROCESSOR_PATH = 'models/preprocessor.joblib'

class InsuranceData(BaseModel):
    age: int
    policy_annual_premium: float
    umbrella_limit: int
    insured_sex: str
    insured_education_level: str
    incident_type: str
    collision_type: str
    incident_severity: str
    authorities_contacted: str
    number_of_vehicles_involved: int
    property_damage: str
    bodily_injuries: int
    witnesses: int
    police_report_available: str
    total_claim_amount: float
    auto_make: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: InsuranceData):
    try:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
            raise HTTPException(status_code=500, detail="Model or preprocessor not found. Please train the model first.")
        
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        
        # Convert input data to DataFrame
        input_df = pd.DataFrame([data.dict()])
        
        # Transform data
        transformed_data = preprocessor.transform(input_df)
        
        # Predict
        prediction = model.predict(transformed_data)
        probability = model.predict_proba(transformed_data)[:, 1]
        
        return {
            "fraud_prediction": int(prediction[0]),
            "fraud_probability": float(probability[0])
        }
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
