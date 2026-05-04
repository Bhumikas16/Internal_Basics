import pandas as pd
import numpy as np
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("recovery_days", axis=1)
y = df["recovery_days"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "SVR": SVR(),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

results = []
best_model = None
best_mae = float("inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

    results.append({
        "name": name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape
    })

    if mae < best_mae:
        best_mae = mae
        best_model = model
        best_name = name

# Save model
joblib.dump(best_model, "models/best_model.pkl")

# Save JSON
output = {
    "experiment_name": "vetpulse-recovery-days",
    "models": results,
    "best_model": best_name,
    "best_metric_name": "mae",
    "best_metric_value": best_mae
}

with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 1 Done")