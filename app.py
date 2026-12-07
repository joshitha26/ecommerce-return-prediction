import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from features import FeatureEngineer

app = FastAPI(
    title="E-Commerce Return Prediction API",
    description="Predict product returns using Machine Learning",
    version="1.0"
)

model = joblib.load("best_model.pkl")

class OrderData(BaseModel):
    order_id: str = "NEW_ORDER"
    product_category: str
    original_price_inr: float
    discount_amount_inr: float
    paid_price_inr: float
    promised_delivery_days: int
    actual_delivery_days: float
    historical_customer_rating: float
    previous_orders: int
    previous_returns: int
    payment_method: str

@app.get("/")
def home():
    return {
        "message": "E-Commerce Return Prediction API is running"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict")
def predict(data: OrderData):
    input_data = pd.DataFrame([
        data.model_dump()
    ])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    result = (
        "Returned"
        if prediction == 1
        else "Not Returned"
    )
    return {
        "order_id": data.order_id,
        "prediction": result,
        "return_probability": round(float(probability), 4)
    }
