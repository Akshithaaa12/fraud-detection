import sys
import os
import pandas as pd
from fastapi.testclient import TestClient

# Add backend to path
sys.path.append(os.path.join(os.getcwd(), 'behaviourguard', 'backend'))

from main import app

client = TestClient(app)

print("Starting verification...")
with client:
    # Test zero baseline
    payload = {'features': {'Amount': 0.0, 'Time': 0.0}}
    print(f"Sending payload: {payload}")
    response = client.post('/predict', json=payload)
    print('Response Status:', response.status_code)
    if response.status_code == 200:
        data = response.json()
        print('Prediction:', data.get('prediction'))
        print('Hybrid Score:', data.get('hybrid_score'))
        print('IF Score:', data.get('if_score'))
        print('XGB Prob:', data.get('xgb_probability'))
    else:
        print('Error:', response.text)
