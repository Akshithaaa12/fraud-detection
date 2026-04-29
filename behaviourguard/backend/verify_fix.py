
import requests
import json

base_url = "http://127.0.0.1:8000"

# 1. Get random fraud sample
print("Fetching random fraud sample...")
r = requests.get(f"{base_url}/random-sample?fraud=true")
sample = r.json()["features"]
print(f"Sample Amount: {sample.get('Amount')}, Time: {sample.get('Time')}")

# 2. Predict
print("Predicting...")
r = requests.post(f"{base_url}/predict", json={"features": sample})
result = r.json()
print(f"Prediction: {result['prediction']}")
print(f"Hybrid Score: {result['hybrid_score']}")
print(f"Is Fraud: {result['is_fraud']}")
