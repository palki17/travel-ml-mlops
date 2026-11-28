"""Retrain the flight price model.

Run from the project root:
    python scripts/retrain.py

Steps: load data -> train 2 models -> log to MLflow -> compare with the
current model on the same test set -> save only if the new one is better.
"""
import json
import os
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(os.getenv("DATA_PATH", "data/flights.csv"))
MODEL_PATH = Path("models/price_model.pkl")
COLUMNS_PATH = Path("models/price_columns.pkl")
REPORT_PATH = Path("reports/retrain_report.json")
FEATURES = ["from", "to", "flightType", "agency"]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    if not DATA_PATH.exists():
        sys.exit(f"Data file not found: {DATA_PATH}")

    flights = pd.read_csv(DATA_PATH)
    X = pd.get_dummies(flights[FEATURES])
    y = flights["price"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.set_experiment("flight_price_retrain")
    candidates = [
        ("linear_regression", LinearRegression(), {}),
        ("random_forest", RandomForestRegressor(n_estimators=50, n_jobs=-1, random_state=42), {"n_estimators": 50}),
    ]

    best = None  # (rmse, name, model, r2)
    for name, model, params in candidates:
        with mlflow.start_run(run_name=name):
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            score, r2 = rmse(y_te, pred), float(r2_score(y_te, pred))
            mlflow.log_params(params)
            mlflow.log_metric("rmse", score)
            mlflow.log_metric("r2", r2)
            print(f"{name}: RMSE={score:.3f} R2={r2:.4f}")
            if best is None or score < best[0]:
                best = (score, name, model, r2)

    # Compare with the model currently in models/ on the SAME test set
    current_rmse = None
    if MODEL_PATH.exists() and COLUMNS_PATH.exists():
        old_model = joblib.load(MODEL_PATH)
        old_cols = joblib.load(COLUMNS_PATH)
        current_rmse = rmse(y_te, old_model.predict(X_te.reindex(columns=old_cols, fill_value=0)))
        print(f"current model: RMSE={current_rmse:.3f}")

    MIN_GAIN = 0.001  # new model must be at least 0.1% better
    improved = current_rmse is None or best[0] < current_rmse * (1 - MIN_GAIN) - 1e-6
    if improved:
        joblib.dump(best[2], MODEL_PATH)
        joblib.dump(list(X.columns), COLUMNS_PATH)
        print(f"Model updated: {best[1]}")
    else:
        print("New model is not better, keeping the current one.")

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "best_candidate": best[1],
        "new_rmse": best[0],
        "new_r2": best[3],
        "current_rmse": current_rmse,
        "model_updated": improved,
    }, indent=2))


if __name__ == "__main__":
    main()
