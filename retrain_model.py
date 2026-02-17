# ==============================================================
# TIME-BASED MODEL RETRAINING SCRIPT
# ==============================================================

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime
import os

# --------------------------------------------------
# Load latest processed data
# --------------------------------------------------
data = pd.read_csv("data/processed_data.csv", index_col=0)

# Separate features and target
X = data.drop(columns=["weekly_price"])
y = data["weekly_price"]

# --------------------------------------------------
# Train model with same hyperparameters
# --------------------------------------------------
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

# --------------------------------------------------
# Save updated model
# --------------------------------------------------
joblib.dump(model, "model.pkl")

# --------------------------------------------------
# Log retraining timestamp
# --------------------------------------------------
with open("retrain_log.txt", "a") as f:
    f.write(f"Model retrained on: {datetime.now()}\n")

print("✅ Model retrained successfully.")