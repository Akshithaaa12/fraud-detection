import os
import argparse
import logging
import pandas as pd
import json
import joblib

from pipeline.config import OUTPUT_DIR, TARGET_COLUMNS, LOG_FORMAT, LOG_DATE_FORMAT
from pipeline.model import split_data, compute_anomaly_scores
from pipeline.xgboost_model import predict_xgboost
from pipeline.evaluation import evaluate_model, find_best_threshold
from pipeline.hybrid_model import combine_scores

def main():
    parser = argparse.ArgumentParser(description="Run Hybrid Decision Pipeline")
    parser.add_argument("--dataset", type=str, default="ieee_cis_cleaned.csv", help="Cleaned dataset filename in output/")
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight for Isolation Forest score in hybrid model")
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    logger = logging.getLogger(__name__)
    
    dataset_path = os.path.join(OUTPUT_DIR, args.dataset)
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset {dataset_path} not found.")
        return
        
    # Load Models & Scaler
    if_model_path = os.path.join(OUTPUT_DIR, "isolation_forest_tuned.pkl")
    xgb_model_path = os.path.join(OUTPUT_DIR, "xgboost_model.pkl")
    scaler_path = os.path.join(OUTPUT_DIR, "scaler.pkl")
    
    if not (os.path.exists(if_model_path) and os.path.exists(xgb_model_path) and os.path.exists(scaler_path)):
        logger.error("Missing trained models or scaler. Run both IF and XGB pipelines first.")
        return
        
    logger.info("Loading pre-trained models and scaler...")
    if_model = joblib.load(if_model_path)
    xgb_model = joblib.load(xgb_model_path)
    scaler = joblib.load(scaler_path)
    
    logger.info(f"Loading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)
    
    dataset_key = "ieee_cis" if "ieee" in args.dataset.lower() or "cis" in args.dataset.lower() else "banksim"
    target_column = TARGET_COLUMNS.get(dataset_key, "isFraud")
    
    df = df.select_dtypes(include=['number'])
    if df.isna().any().any():
        df.fillna(0, inplace=True)
        
    logger.info("Generating data splits...")
    _, _, _, X_test, y_test = split_data(df, target_column)
    
    logger.info("Scaling test data...")
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    # 1. Isolation Forest Predictions
    logger.info("Generating Isolation Forest scores...")
    if_scores = compute_anomaly_scores(if_model, X_test_scaled)
    
    # 2. XGBoost Predictions
    logger.info("Generating XGBoost probabilities...")
    xgb_probs, _ = predict_xgboost(xgb_model, X_test_scaled)
    
    # 3. Hybrid Combination
    logger.info(f"Combining scores (weighted, alpha={args.alpha})...")
    final_scores = combine_scores(if_scores, xgb_probs, method="weighted", alpha=args.alpha)
    
    # 4. Threshold Tuning on Hybrid Scores
    logger.info("Tuning threshold on Hybrid scores...")
    best_threshold = find_best_threshold(y_test, final_scores)
    
    # 5. Evaluate Hybrid
    logger.info("Evaluating Hybrid Model on Test Set...")
    hybrid_metrics = evaluate_model(y_test, final_scores, best_threshold)
    
    # Load and print comparisons if available
    logger.info("\n--- FINAL COMPARISON ---")
    
    if_metrics_path = os.path.join(OUTPUT_DIR, "test_metrics.json")
    if os.path.exists(if_metrics_path):
        with open(if_metrics_path, 'r') as f:
            if_m = json.load(f)
        logger.info("Isolation Forest (Unsupervised Baseline):")
        logger.info(f"  AUPRC: {if_m.get('AUPRC', 0):.4f} | F1: {if_m.get('F1 Score', 0):.4f} | Precision: {if_m.get('Precision', 0):.4f} | Recall: {if_m.get('Recall', 0):.4f}")
    
    xgb_metrics_path = os.path.join(OUTPUT_DIR, "xgboost_test_metrics.json")
    if os.path.exists(xgb_metrics_path):
        with open(xgb_metrics_path, 'r') as f:
            xgb_m = json.load(f)
        logger.info("XGBoost (Supervised Baseline):")
        logger.info(f"  AUPRC: {xgb_m.get('AUPRC', 0):.4f} | F1: {xgb_m.get('F1 Score', 0):.4f} | Precision: {xgb_m.get('Precision', 0):.4f} | Recall: {xgb_m.get('Recall', 0):.4f}")

    logger.info("Hybrid Model (Weighted Combination):")
    logger.info(f"  AUPRC: {hybrid_metrics['AUPRC']:.4f} | F1: {hybrid_metrics['F1 Score']:.4f} | Precision: {hybrid_metrics['Precision']:.4f} | Recall: {hybrid_metrics['Recall']:.4f}")
    
    # Save hybrid metrics
    hybrid_metrics_path = os.path.join(OUTPUT_DIR, "hybrid_test_metrics.json")
    with open(hybrid_metrics_path, 'w') as f:
        json.dump(hybrid_metrics, f, indent=4)
        
    logger.info("Hybrid Pipeline execution completed successfully!")

if __name__ == "__main__":
    main()
