import os
import argparse
import logging
import pandas as pd
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pipeline.config import OUTPUT_DIR, TARGET_COLUMNS, LOG_FORMAT, LOG_DATE_FORMAT
from pipeline.model import split_data, train_isolation_forest, compute_anomaly_scores, predict_labels
from pipeline.evaluation import evaluate_model, find_best_threshold
from pipeline.tuning import run_optuna_optimization

def main():
    parser = argparse.ArgumentParser(description="Run Phase 3 Model Training Pipeline")
    parser.add_argument("--dataset", type=str, default="ieee_cis_cleaned.csv", help="Cleaned dataset filename in output/")
    parser.add_argument("--n_trials", type=int, default=20, help="Number of Optuna trials")
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    logger = logging.getLogger(__name__)
    
    dataset_path = os.path.join(OUTPUT_DIR, args.dataset)
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset {dataset_path} not found. Please run the data pipeline first.")
        return
        
    logger.info(f"Loading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)
    
    # Determine dataset key for target column
    if "ieee" in args.dataset.lower() or "cis" in args.dataset.lower():
        dataset_key = "ieee_cis"
    elif "banksim" in args.dataset.lower():
        dataset_key = "banksim"
    elif "paysim" in args.dataset.lower():
        dataset_key = "paysim"
    elif "upi" in args.dataset.lower():
        dataset_key = "upi_2024"
    else:
        # Default fallback
        dataset_key = "ieee_cis"
        
    target_column = TARGET_COLUMNS.get(dataset_key, "isFraud")
    
    logger.info(f"Using target column: {target_column}")
    
    # Drop columns that shouldn't be in the model
    df = df.select_dtypes(include=['number'])
    
    # 1. Split Data (80% Train, 20% Test)
    logger.info("Splitting data into Train and Test sets...")
    X_train_normal_all, X_train_all, y_train_all, X_test, y_test = split_data(df, target_column)
    
    # 2. Add Feature Scaling
    logger.info("Fitting and applying StandardScaler...")
    scaler = StandardScaler()
    X_train_all_scaled = pd.DataFrame(scaler.fit_transform(X_train_all), columns=X_train_all.columns, index=X_train_all.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    X_train_normal_all_scaled = X_train_all_scaled.copy()
    
    scaler_path = os.path.join(OUTPUT_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    logger.info(f"Saved StandardScaler to {scaler_path}")
    
    # 3. Improve Contamination Parameter
    fraud_rate = float(y_train_all.mean())
    fixed_contamination = min(max(fraud_rate, 0.01), 0.05)
    logger.info(f"Calculated fraud rate: {fraud_rate:.6f}")
    logger.info(f"Setting fixed contamination: {fixed_contamination:.6f}")

    # 4. Create Validation Set for Optuna
    logger.info("Creating validation set for hyperparameter tuning...")
    X_train_tune, X_val, y_train_tune, y_val = train_test_split(
        X_train_all_scaled, y_train_all, test_size=0.2, stratify=y_train_all, random_state=42
    )
    # Model trains on full dataset now
    X_train_tune_normal = X_train_tune.copy()
    
    # 5. Optuna Optimization
    logger.info("Starting Hyperparameter Tuning...")
    best_params = run_optuna_optimization(X_train_tune_normal, X_val, y_val, fixed_contamination, n_trials=args.n_trials)
    
    # Inject fixed contamination into params
    best_params["contamination"] = fixed_contamination
    
    # Save best parameters
    params_path = os.path.join(OUTPUT_DIR, "best_params.json")
    with open(params_path, 'w') as f:
        json.dump(best_params, f, indent=4)
    logger.info(f"Saved best parameters to {params_path}")
    
    # 6. Retrain Model on full training data
    logger.info("Retraining Isolation Forest with best parameters on full training set...")
    final_model = train_isolation_forest(X_train_normal_all_scaled, params=best_params)
    
    # 7. Find Best Threshold using the validation set
    logger.info("Finding best threshold...")
    val_scores_full = compute_anomaly_scores(final_model, X_val)
    best_threshold = find_best_threshold(y_val, val_scores_full)
    
    # 8. Evaluate on Test Set
    logger.info("Evaluating on Test Set...")
    test_scores = compute_anomaly_scores(final_model, X_test_scaled)
    test_metrics = evaluate_model(y_test, test_scores, best_threshold)
    
    # Save test metrics
    metrics_path = os.path.join(OUTPUT_DIR, "test_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=4)
    logger.info(f"Saved test metrics to {metrics_path}")
    
    # 9. Save Model
    model_path = os.path.join(OUTPUT_DIR, "isolation_forest_tuned.pkl")
    joblib.dump(final_model, model_path)
    logger.info(f"Saved final model to {model_path}")
    
    logger.info("Phase 3 Pipeline execution completed successfully!")

if __name__ == "__main__":
    main()
