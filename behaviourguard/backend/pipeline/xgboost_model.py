import logging
import pandas as pd
import numpy as np
import xgboost as xgb

logger = logging.getLogger(__name__)

def train_xgboost_model(X_train: pd.DataFrame, y_train: np.ndarray, params: dict = None) -> xgb.XGBClassifier:
    """
    Trains an XGBoost classifier with proper handling for class imbalance.
    """
    num_fraud = sum(y_train)
    num_normal = len(y_train) - num_fraud
    
    # Handle edge cases to avoid division by zero
    if num_fraud == 0:
        logger.warning("No fraud cases found in the training set! scale_pos_weight will be set to 1.")
        scale_pos_weight = 1.0
    else:
        scale_pos_weight = num_normal / num_fraud

    logger.info(f"Computed scale_pos_weight: {scale_pos_weight:.2f} (Normal: {num_normal}, Fraud: {num_fraud})")

    if params is None:
        params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "eval_metric": "logloss"
        }
    
    # Inject scale_pos_weight
    params["scale_pos_weight"] = scale_pos_weight
    
    logger.info(f"Training XGBoost model with params: {params}")
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    return model

def predict_xgboost(model: xgb.XGBClassifier, X: pd.DataFrame, threshold: float = 0.5):
    """
    Returns predicted probabilities and predicted labels based on the threshold.
    """
    # Probability of the positive class (fraud)
    probas = model.predict_proba(X)[:, 1]
    
    # Generate binary labels
    labels = (probas >= threshold).astype(int)
    
    return probas, labels
