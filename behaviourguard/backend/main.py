"""
BehaviorGuard — FastAPI backend
Explainable Fraud Detection with Adversarial Robustness
"""

import os
import sys
import traceback
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Any
import joblib
import pandas as pd
import numpy as np
import shap

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class TransactionInput(BaseModel):
    features: Dict[str, Any]

class BatchInput(BaseModel):
    transactions: List[Dict[str, Any]]

# ---------------------------------------------------------------------------
# App lifecycle — train / load model once on startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    from model import dataset_exists, train_model
    if dataset_exists():
        try:
            train_model()
            app.state.model_ready = True
        except Exception as e:
            print(f"[WARN] Model init failed: {e}")
            traceback.print_exc()
            app.state.model_ready = False
    else:
        print(
            "[WARN] creditcard.csv not found. Place it in the data/ folder. "
            "Endpoints will return errors until the dataset is available."
        )
        app.state.model_ready = False
        
    try:
        # Load new Phase 3 models if available
        output_dir = os.path.join(os.path.dirname(__file__), "output")
        app.state.if_model = joblib.load(os.path.join(output_dir, "isolation_forest_tuned.pkl"))
        app.state.xgb_model = joblib.load(os.path.join(output_dir, "xgboost_model.pkl"))
        app.state.scaler = joblib.load(os.path.join(output_dir, "scaler.pkl"))
        app.state.shap_explainer = shap.TreeExplainer(app.state.xgb_model)
        app.state.hybrid_ready = True
        print("[INFO] Hybrid models loaded successfully.")
    except Exception as e:
        print(f"[WARN] Hybrid models not found or failed to load: {e}")
        app.state.hybrid_ready = False
        
    yield

app = FastAPI(
    title="BehaviorGuard API",
    description="Explainable Fraud Detection with Adversarial Robustness",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _require_model():
    if not getattr(app.state, "model_ready", False):
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not ready. Make sure creditcard.csv is in the data/ "
                "folder and restart the server."
            ),
        )

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def compute_if_score(model, X_scaled):
    # Return anomaly score. Normalize to [0,1]
    # For IsolationForest, decision_function is negative for anomalies.
    raw = model.decision_function(X_scaled)[0]
    score = 1.0 / (1.0 + np.exp(raw * 5))
    return float(np.clip(score, 0.0, 1.0))

def compute_xgb_prob(model, X_scaled):
    # Return probability of fraud
    return float(model.predict_proba(X_scaled)[0, 1])

def hybrid_decision(if_score, xgb_prob):
    # Use weighted approach: 0.5 * if_score + 0.5 * xgb_prob
    final_score = 0.5 * if_score + 0.5 * xgb_prob
    prediction = "FRAUD" if final_score > 0.5 else "NORMAL"
    return float(final_score), prediction

def generate_shap_explanation(explainer, input_data, feature_names):
    # Compute SHAP values
    shap_values = explainer(input_data)
    
    # Extract feature contributions
    sv = shap_values.values[0]
    
    # Create list of {"feature": ..., "impact": ...}
    explanations = [{"feature": str(f), "impact": float(v)} for f, v in zip(feature_names, sv)]
    
    # Sort features by absolute SHAP value (descending)
    explanations.sort(key=lambda x: abs(x["impact"]), reverse=True)
    
    # Select top 5 most important features
    return explanations[:5]

@app.post("/predict")
def predict(tx: TransactionInput):
    if not getattr(app.state, "hybrid_ready", False):
        raise HTTPException(status_code=503, detail="Hybrid models not loaded.")
        
    import time
    start_time = time.time()
    
    # 1. Convert to DataFrame
    df = pd.DataFrame([tx.features])
    
    # 2. Apply preprocessing & feature engineering
    # For single inference without historical context, we map existing features and pad missing.
    scaler = app.state.scaler
    expected_cols = scaler.feature_names_in_
    
    for col in expected_cols:
        if col not in df.columns:
            # Case-insensitive check
            found = False
            for c in df.columns:
                if c.lower() == col.lower():
                    df[col] = df[c]
                    found = True
                    break
            
            if not found:
                # Synonym mapping
                if col in ['TransactionAmt', 'amount'] and 'Amount' in df.columns:
                    df[col] = df['Amount']
                elif col in ['TransactionDT', 'time', 'transaction_hour'] and 'Time' in df.columns:
                    df[col] = df['Time']
                else:
                    df[col] = 0.0
                
    X = df[expected_cols]
    
    # 3. Apply scaler
    X_scaled = pd.DataFrame(scaler.transform(X), columns=expected_cols, index=X.index)
    
    # 4. Generate scores
    if_score = compute_if_score(app.state.if_model, X_scaled)
    xgb_prob = compute_xgb_prob(app.state.xgb_model, X_scaled)
    final_score, prediction = hybrid_decision(if_score, xgb_prob)
    
    # 5. Generate SHAP explanation if FRAUD
    explanation = []
    if prediction == "FRAUD":
        explanation = generate_shap_explanation(
            app.state.shap_explainer, 
            X_scaled, 
            expected_cols
        )
    
    # 6. Add Logging
    print(f"[PREDICT] Received TX. IF: {if_score:.4f} | XGB: {xgb_prob:.4f} | Hybrid: {final_score:.4f} => {prediction}")
    
    elapsed = (time.time() - start_time) * 1000
    
    # 7. Return structured response
    return {
        "if_score": if_score,
        "xgb_probability": xgb_prob,
        "hybrid_score": final_score,
        "prediction": prediction,
        "explanation": explanation,
        
        # Legacy fields for backward compatibility with older UI components
        "anomaly_score": final_score,
        "is_fraud": prediction == "FRAUD",
        "risk_level": "CRITICAL" if prediction == "FRAUD" else "NONE",
        "rules_triggered": ["Hybrid model triggered due to high anomaly and probability score."] if prediction == "FRAUD" else ["Transaction normal"],
        "recommendations": ["Block transaction", "Review account"] if prediction == "FRAUD" else ["Approve transaction"],
        "processing_time_ms": round(elapsed, 2)
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_ready": getattr(app.state, "model_ready", False),
        "hybrid_ready": getattr(app.state, "hybrid_ready", False),
    }

@app.get("/features")
def get_features():
    """Return the list of features expected by the active model."""
    if getattr(app.state, "hybrid_ready", False):
        return {"features": list(app.state.scaler.feature_names_in_)}
    
    # Fallback to model.py features if hybrid not ready
    from model import feature_names
    if feature_names:
        return {"features": feature_names}
    
    return {"features": []}


@app.post("/analyze")
def analyze(tx: TransactionInput):
    _require_model()
    from model import analyze_transaction
    return analyze_transaction(tx.features)


@app.post("/batch-analyze")
def batch_analyze(batch: BatchInput):
    _require_model()
    from model import analyze_transaction
    results = [analyze_transaction(t) for t in batch.transactions]
    return {"results": results}


@app.get("/simulate-adversarial")
def simulate_adversarial():
    _require_model()
    from model import simulate_adversarial_fraudster
    result = simulate_adversarial_fraudster()
    if result is None:
        raise HTTPException(status_code=500, detail="No fraud samples available for simulation.")
    return result


@app.get("/stats")
def stats():
    _require_model()
    from model import get_stats
    s = get_stats()
    if s is None:
        raise HTTPException(status_code=500, detail="Stats not available yet.")
    return s


@app.get("/random-sample")
def random_sample(fraud: bool = True):
    # Try to get from Phase 3 output first
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    ieee_path = os.path.join(output_dir, "ieee_cis_cleaned.csv")
    
    if os.path.exists(ieee_path):
        try:
            df = pd.read_csv(ieee_path)
            target = "isFraud"
            subset = df[df[target] == (1 if fraud else 0)]
            if not subset.empty:
                row = subset.sample(1).iloc[0]
                # Return only the features the model expects, but map to UI names
                res = {}
                for k in row.index:
                    if k == 'TransactionAmt':
                        res['Amount'] = float(row[k])
                    elif k == 'TransactionDT':
                        res['Time'] = float(row[k])
                    elif k.startswith('V'):
                        # Include V features that the UI might use (V1-V28)
                        res[k] = float(row[k])
                    else:
                        # Keep original names for other features
                        res[k] = float(row[k])
                return {"features": res}
        except Exception as e:
            print(f"[WARN] Failed to get sample from IEEE-CIS data: {e}")

    # Fallback to raw sample from model.py implementation
    _require_model()
    from model import get_raw_random_sample
    sample = get_raw_random_sample(fraud=fraud)
    if sample is None:
        raise HTTPException(status_code=500, detail="No samples available.")
    return {"features": sample}


# ---------------------------------------------------------------------------
# Phase 2 — Pipeline statistics endpoint
# ---------------------------------------------------------------------------

BEHAVIORAL_FEATURES = [
    "transaction_velocity_1hr",
    "transaction_velocity_24hr",
    "amount_deviation",
    "device_change_flag",
    "time_of_day_anomaly",
    "new_payee_flag",
    "round_amount_flag",
    "failed_txn_rate_7d",
]

TARGET_MAP = {
    "ieee_cis": "isFraud",
    "paysim":   "isFraud",
    "banksim":  "fraud",
}

@app.get("/pipeline-stats")
def pipeline_stats():
    """
    Return behavioral feature statistics from Phase 2 pipeline outputs.
    For each dataset, returns per-feature means split by fraud/legit label,
    plus overall coverage and dataset-level summary.
    """
    import glob
    import pandas as pd
    import numpy as np

    output_dir = os.path.join(os.path.dirname(__file__), "output")
    datasets_out = {}

    for ds_name, target_col in TARGET_MAP.items():
        csv_path = os.path.join(output_dir, f"{ds_name}_cleaned.csv")
        feat_path = os.path.join(output_dir, f"{ds_name}_selected_features.txt")

        if not os.path.exists(csv_path):
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            continue

        # Determine which behavioral features are actually present
        present = [f for f in BEHAVIORAL_FEATURES if f in df.columns]
        if not present:
            continue

        ds_stats = {
            "dataset": ds_name,
            "total_rows": len(df),
            "fraud_rows": int(df[target_col].sum()) if target_col in df.columns else 0,
            "features_present": present,
            "feature_stats": [],
        }

        if target_col in df.columns:
            legit = df[df[target_col] == 0]
            fraud = df[df[target_col] == 1]
        else:
            legit = df
            fraud = pd.DataFrame(columns=df.columns)

        for feat in present:
            legit_mean = float(legit[feat].mean()) if len(legit) > 0 else 0.0
            fraud_mean = float(fraud[feat].mean()) if len(fraud) > 0 else 0.0
            overall_mean = float(df[feat].mean())
            overall_std  = float(df[feat].std())

            ds_stats["feature_stats"].append({
                "feature": feat,
                "overall_mean": round(overall_mean, 4),
                "overall_std":  round(overall_std, 4),
                "legit_mean":   round(legit_mean, 4),
                "fraud_mean":   round(fraud_mean, 4),
                "lift": round((fraud_mean - legit_mean), 4),
            })

        # Selected features list
        selected = []
        if os.path.exists(feat_path):
            with open(feat_path) as f:
                selected = [l.strip() for l in f if l.strip()]
        ds_stats["selected_features"] = selected

        datasets_out[ds_name] = ds_stats

    if not datasets_out:
        raise HTTPException(
            status_code=404,
            detail="No pipeline output found. Run `python -m pipeline.run_data_pipeline` first.",
        )

    return {"datasets": datasets_out}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

