# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import time
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

MODEL_PATH = "model/model.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI()

REQUEST_COUNT = Counter('app_requests_total', 'Total number of requests', ['endpoint'])
REQUEST_LATENCY = Histogram('app_request_latency_seconds', 'Request latency', ['endpoint'])
PREDICTION_GAUGE = Gauge('last_prediction_value', 'Last model prediction')

class Input(BaseModel):
    hour: int
    dow: int
    temp: float
    level: float

@app.post("/predict")
def predict(inp: Input):
    start = time.time()
    REQUEST_COUNT.labels(endpoint="/predict").inc()
    X = [[inp.hour, inp.dow, inp.temp, inp.level]]
    pred = model.predict(X)[0]
    PREDICTION_GAUGE.set(pred)
    REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - start)
    return {"time_to_full": float(pred)}

@app.get("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}
