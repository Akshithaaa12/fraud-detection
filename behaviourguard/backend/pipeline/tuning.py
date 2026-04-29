import optuna
import pandas as pd
import numpy as np
import logging
from sklearn.metrics import average_precision_score
from pipeline.model import train_isolation_forest, compute_anomaly_scores

logger = logging.getLogger(__name__)

def objective(trial, X_train_normal: pd.DataFrame, X_val: pd.DataFrame, y_val: np.ndarray, fixed_contamination: float):
    """
    Optuna objective function for tuning Isolation Forest.
    Trains on data and evaluates AUPRC on validation set.
    """
    # Define hyperparameter search space
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_samples": trial.suggest_categorical("max_samples", ["auto", 0.5, 0.75, 1.0]),
        "contamination": fixed_contamination,
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        "n_jobs": -1
    }
    
    try:
        # Train model on purely normal training data
        model = train_isolation_forest(X_train_normal, params=params, random_state=42)
        
        # Predict anomaly scores on validation set (which contains mixed normal/fraud)
        val_scores = compute_anomaly_scores(model, X_val)
        
        # Evaluate using AUPRC (Average Precision Score)
        auprc = average_precision_score(y_val, val_scores)
        
        return auprc
    except Exception as e:
        logger.error(f"Trial failed: {e}")
        return 0.0

def run_optuna_optimization(X_train_normal: pd.DataFrame, X_val: pd.DataFrame, y_val: np.ndarray, fixed_contamination: float, n_trials: int = 50):
    """
    Orchestrates the optuna study to find best hyperparameters.
    """
    logger.info(f"Starting Optuna optimization for {n_trials} trials...")
    
    # We want to maximize AUPRC
    study = optuna.create_study(direction="maximize")
    
    # Pass data into the objective
    study.optimize(lambda trial: objective(trial, X_train_normal, X_val, y_val, fixed_contamination), n_trials=n_trials)
    
    logger.info(f"Optimization finished.")
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best AUPRC: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")
    
    return study.best_params
