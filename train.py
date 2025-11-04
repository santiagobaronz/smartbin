import os
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib
import numpy as np

df = pd.read_csv("data/smartbin_data.csv")
features = ["hour", "dow", "temp", "level"]
X = df[features]
y = df["time_to_full"]

Xtrain, Xval, ytrain, yval = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run():
    n_estimators = 100
    max_depth = 6
    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(Xtrain, ytrain)
    preds = model.predict(Xval)
    rmse = np.sqrt(mean_squared_error(yval, preds))

    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("rmse", rmse)

    # guarda artefacto del modelo
    mlflow.sklearn.log_model(model, "model")

    # adicionalmente guardar un pickle
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/model.joblib")
    mlflow.log_artifact("model/model.joblib")

    print("run complete, rmse:", rmse)
