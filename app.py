from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "models/iris_model.joblib"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run train.py or dvc pull first."
    )

model = joblib.load(MODEL_PATH)

app = FastAPI(title="IRIS Prediction API")


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    logger.info("Health check request received")
    return {"message": "IRIS API is running"}


@app.post("/predict")
def predict(data: IrisFeatures):
    logger.info(f"Prediction request: {data.dict()}")

    prediction = model.predict([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])[0]

    logger.info(f"Prediction: {prediction}")

    return {"prediction": prediction}