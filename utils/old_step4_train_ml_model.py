import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load the historical dataset you collected from SUMO
df = pd.read_csv("historical_traffic_data.csv")
print(
    f"Loaded {len(df)} traffic records across {df['intersection_id'].nunique()}"
    " intersections."
)

# 2. Convert intersection_id to string/category codes so it works with any junction name
df["node_code"] = df["intersection_id"].astype(str).astype("category").cat.codes
node_mapping = dict(
    zip(df["intersection_id"].astype(str), df["node_code"])
)

# 3. Define Clues/Features (X) and Future Target to Predict (y)
# Units: PCU for traffic loads, seconds (s) for wait time, count for neighbors
feature_cols = [
    "node_code",
    "num_neighbors",
    "current_halted_pcu",
    "moving_approaching_pcu",
    "neighbor_outflow_pcu",
    "avg_wait_time_sec",
]
X = df[feature_cols]
y = df["future_pcu_in_30s"]

# 4. Split data: 80% to teach the AI (Train), 20% to test the AI on unseen traffic (Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train the Random Forest ML Model (100 trees working in parallel)
print("Training Machine Learning Traffic Predictor...")
ml_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
ml_model.fit(X_train, y_train)

# 6. Test the Model and print Accuracy
predictions = ml_model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n==========================================")
print("   ML MODEL TRAINING COMPLETE!")
print(f"   Accuracy (R2 Score) : {r2 * 100:.2f}%")
print(f"   Average Error (MAE) : +/- {mae:.2f} PCU")
print("==========================================\n")

# 7. Save the trained AI brain to a file so SUMO can use it live!
joblib.dump(
    {"model": ml_model, "node_mapping": node_mapping},
    "traffic_predictor_brain.pkl",
)
print("Saved trained AI brain to 'traffic_predictor_brain.pkl'!")