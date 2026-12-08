import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

MODEL_PKL = r"D:\SumoAndPython\models\st_traffic_predictor.pkl"
HIST_CSV = r"D:\SumoAndPython\data\historical_time_of_day_data.csv"

brain = joblib.load(MODEL_PKL)
model = brain["model"]
feature_cols = brain["feature_cols"]
node_mapping = brain["node_mapping"]

df = pd.read_csv(HIST_CSV)
df["node_code"] = df["intersection_id"].astype(str).map(node_mapping).fillna(0)

X = df[feature_cols]
y = df["future_pcu_in_30s"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preds = model.predict(X_test)

r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mean_actual = y_test.mean()

# Measure real-time inference speed for all 43 intersections in one batch
sample_43 = X_test.iloc[:43]
t0 = time.perf_counter()
for _ in range(100):
  model.predict(sample_43)
avg_latency_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0

print(f"Total Dataset Rows      : {len(df)} (Train: {len(X_train)}, Test: {len(X_test)})")
print(f"Saved R2 Score          : {brain['r2']:.4f}")
print(f"Test R2 Score (Eff.)    : {r2:.4f} ({r2 * 100:.2f}%)")
print(f"MAE                     : {mae:.4f} PCU")
print(f"RMSE                    : {rmse:.4f} PCU")
print(f"Mean Actual 30s Load    : {mean_actual:.4f} PCU")
print(f"Batch Inference (43 TLS): {avg_latency_ms:.2f} ms")

print("\n--- Feature Importance Ranking ---")
imp = sorted(
    zip(feature_cols, model.feature_importances_),
    key=lambda x: x[1],
    reverse=True,
)
for feat, score in imp:
  print(f"{feat:<25s}: {score * 100:.2f}%")