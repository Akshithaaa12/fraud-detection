import os
import argparse
import logging
import pandas as pd
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pipeline.config import OUTPUT_DIR, TARGET_COLUMNS, LOG_FORMAT, LOG_DATE_FORMAT
from pipeline.model import split_data
from pipeline.evaluation import evaluate_model, find_best_threshold
from pipeline.xgboost_model import train_xgboost_model, predict_xgboost

def main():
    parser = argparse.ArgumentParser(description="Run Supervised XGBoost Pipeline")
    parser.add_argument("--dataset", type=str, default="ieee_cis_cleaned.csv", help="Cleaned dataset filename in output/")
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
    
    # Ensure input is purely numeric (drop categorical identifiers that shouldn't be in model)
    df = df.select_dtypes(include=['number'])
    
    # Ensure no NaNs are present
    if df.isna().any().any():
        logger.warning("Found NaNs in dataset! Filling with 0. Ideally, preprocessing handles this.")
        df.fillna(0, inplace=True)
    
    # 1. Split Data (80% Train, 20% Test) using existing utility
    logger.info("Splitting data into Train and Test sets...")
    _, X_train, y_train, X_test, y_test = split_data(df, target_column)
    
    # 2. Add Feature Scaling
    logger.info("Fitting and applying StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    # 3. Create Validation Set for Threshold Tuning
    logger.info("Creating validation set for threshold tuning...")
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train_scaled, y_train, test_size=0.2, stratify=y_train, random_state=42
    )
    
    # 4. Train XGBoost Model on the subset
    logger.info("Training XGBoost Model on training subset...")
    model = train_xgboost_model(X_train_sub, y_train_sub)
    
    # 5. Generate Predictions & Find Best Threshold
    val_probas, _ = predict_xgboost(model, X_val)
    best_threshold = find_best_threshold(y_val, val_probas)
    logger.info(f"Optimal threshold found on validation set: {best_threshold:.4f}")
    
    # 6. Retrain Model on full Train set
    logger.info("Retraining XGBoost Model on full Train set...")
    model = train_xgboost_model(X_train_scaled, y_train)
    
    # 7. Evaluate on Test Set
    logger.info("Evaluating XGBoost on Test Set...")
    test_probas, _ = predict_xgboost(model, X_test_scaled, threshold=best_threshold)
    test_metrics = evaluate_model(y_test, test_probas, best_threshold)
    
    # Save test metrics
    metrics_path = os.path.join(OUTPUT_DIR, "xgboost_test_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=4)
    logger.info(f"Saved test metrics to {metrics_path}")
    
    # 8. Save Model
    model_path = os.path.join(OUTPUT_DIR, "xgboost_model.pkl")
    joblib.dump(model, model_path)
    logger.info(f"Saved final model to {model_path}")
    
    logger.info("XGBoost Supervised Pipeline execution completed successfully!")

if __name__ == "__main__":
    main()
