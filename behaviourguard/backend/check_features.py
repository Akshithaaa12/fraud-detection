
import os
import joblib

output_dir = r"c:\Users\Hemasri\OneDrive\Desktop\major project\fraud-detection\behaviourguard\backend\output"
scaler_path = os.path.join(output_dir, "scaler.pkl")

if os.path.exists(scaler_path):
    scaler = joblib.load(scaler_path)
    print("Scaler feature names:", scaler.feature_names_in_)
else:
    print("Scaler not found.")
