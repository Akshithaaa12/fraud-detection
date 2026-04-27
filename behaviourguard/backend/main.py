"""
BehaviorGuard — FastAPI backend
Explainable Fraud Detection with Adversarial Robustness
"""

import os
import sys
import traceback
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Any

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

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_ready": getattr(app.state, "model_ready", False),
    }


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
    _require_model()
    from model import get_random_sample
    sample = get_random_sample(fraud=fraud)
    if sample is None:
        raise HTTPException(status_code=500, detail="No samples available.")
    return {"features": sample}
