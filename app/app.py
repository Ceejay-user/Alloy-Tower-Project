
import sys
from pathlib import Path
root_path = Path(__file__).resolve().parent.parent
sys.path.append(str(root_path))

import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.pyfunc
import uvicorn
from mlflow.tracking import MlflowClient
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, Optional
from contextlib import asynccontextmanager

TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "alloy_tower_model"
MODEL_VERSION = "1"
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

ml_models = {
    "metadata_mape": 0.1203 # Fallback default
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    try:
        model = mlflow.pyfunc.load_model(MODEL_URI)
        ml_models['pipeline'] = model
        print('MLflow model loaded successfully')

        # 3. Fetch the logged MAPE metric from the specific run
        run_id = model.metadata.run_id
        run_data = client.get_run(run_id).data
        mape_value = run_data.metrics.get("mape")

        if mape_value:
            ml_models["metadata_mape"] = float(mape_value)
            print(f"Model loaded with dynamic MAPE: {mape_value:.4f}")
        else:
            print("MAPE metric not found in MLflow run; using default.")
    except Exception as e:
        print(f"Error loading model: {e}")
    yield
    ml_models.clear()

app = FastAPI(
    title = "Alloy Tower Real Estate Predictions",
    version = MODEL_VERSION,
    lifespan = lifespan
)

class PredictRequest(BaseModel):
    sqft: int = Field(5329)
    bedrooms: int = Field(7, ge=1, le=15)
    bathrooms: float = Field(3.5)
    latitude: float = Field(23.088205)
    longitude: float = Field(-131.493490)
    city: str = Field(..., json_schema_extra={"example": "Kansas City"})
    county: str = Field(..., json_schema_extra={"example": "Jackson"})
    zip_code: int = Field(59615)
    property_type: Literal['Single Family', 'Townhouse', 'Condo', 'Multi Family'] = Field(..., json_schema_extra={"example": "Townhouse"})
    state: Literal['HI', 'PA', 'MO', 'NY', 'AZ', 'MI', 'TX', 'OH', 'IN', 'GA', 'IL',
       'NC', 'FL', 'MD', 'NV', 'MN', 'CA', 'TN', 'ID', 'CO', 'KY', 'SC',
       'MA', 'NE', 'WA', 'UT', 'VA', 'KS', 'OK', 'OR', 'MT', 'LA', 'NM'] = Field(..., json_schema_extra={"example": "MO"})
    unit: Optional[str] = None
    assessed_value: float = Field(151316.00)
    annual_tax: float = Field(2999.49)
    lot_size_sqft: int = Field(8479)
    year_built: int = Field(2010)

class PredictResponse(BaseModel):
    price: float
    lower_bound: float
    upper_bound: float
    confidence_interval_pct: float
    model_version: str

@app.post('/predict', response_model=PredictResponse)
def predict(request: PredictRequest):
    model = ml_models.get('pipeline')
    mape = ml_models.get('metadata_mape')
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        input_data = pd.DataFrame([request.model_dump()])
        print(input_data.columns)
        prediction = float(model.predict(input_data)[0])

        lower = prediction * (1 - mape)
        upper = prediction * (1 + mape)
        return PredictResponse(
            price = round(prediction, 2),
            lower_bound = round(lower, 2),
            upper_bound = round(upper, 2),
            confidence_interval_pct = round(mape * 100, 2),
            model_version = str(MODEL_VERSION)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)