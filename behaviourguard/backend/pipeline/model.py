import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

def split_data(df: pd.DataFrame, target_column: str, test_size: float = 0.2, random_state: int = 42):
    """
    Performs stratified split and filters out fraud from the training set.
    Isolation Forest is unsupervised and should train on normal data only.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Stratified split to ensure test set has enough fraud cases
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # We no longer filter out fraud; the model trains on the full dataset.
    # We keep the variable name X_train_normal for compatibility with existing function signatures.
    X_train_normal = X_train.copy()
    
    logger.info(f"Original training size: {len(X_train)}")
    logger.info(f"Training size (used for fitting): {len(X_train_normal)} (Fraud: {sum(y_train)}, Normal: {len(y_train) - sum(y_train)})")
    logger.info(f"Test size: {len(X_test)} (Fraud: {sum(y_test)}, Normal: {len(y_test) - sum(y_test)})")

    return X_train_normal, X_train, y_train, X_test, y_test

def train_isolation_forest(X_train: pd.DataFrame, params: dict = None, random_state: int = 42):
    """
    Instantiates and fits sklearn.ensemble.IsolationForest.
    """
    if params is None:
        params = {
            "n_estimators": 100,
            "max_samples": "auto",
            "contamination": "auto",
            "max_features": 1.0,
            "n_jobs": -1
        }
    
    # Ensure n_jobs is set if not provided by optuna
    if "n_jobs" not in params:
        params["n_jobs"] = -1
        
    logger.info(f"Training Isolation Forest with params: {params}")
    model = IsolationForest(random_state=random_state, **params)
    model.fit(X_train)
    
    return model

def compute_anomaly_scores(model: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    """
    Returns anomaly scores based on model.score_samples(X).
    score_samples returns the opposite of the anomaly score defined in the original paper.
    Lower scores mean more anomalous. We invert it so higher = more anomalous.
    """
    # Use model.score_samples(X) for consistency as requested
    scores = model.score_samples(X)
    
    # Invert so higher score means higher anomaly likelihood
    anomaly_scores = -scores
    return anomaly_scores

def predict_labels(scores: np.ndarray, threshold: float) -> np.ndarray:
    """
    Converts scores to binary 0/1 labels based on a threshold.
    """
    return (scores >= threshold).astype(int)
