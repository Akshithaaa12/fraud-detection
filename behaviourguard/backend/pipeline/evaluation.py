import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)
import logging
from pipeline.model import predict_labels

logger = logging.getLogger(__name__)

def evaluate_model(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """
    Computes AUPRC, F1 Score, Precision, Recall, and Confusion Matrix.
    Does not compute accuracy, since it's misleading for highly imbalanced data.
    """
    y_pred = predict_labels(scores, threshold)
    
    auprc = average_precision_score(y_true, scores)
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        "AUPRC": float(auprc),
        "F1 Score": float(f1),
        "Precision": float(precision),
        "Recall": float(recall),
        "Confusion Matrix": cm.tolist()
    }
    
    logger.info(f"Evaluation Metrics at threshold {threshold:.4f}:")
    for k, v in metrics.items():
        if k != "Confusion Matrix":
            logger.info(f"  {k}: {v:.4f}")
        else:
            logger.info(f"  {k}:\n{np.array(v)}")
            
    return metrics

def find_best_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """
    Dynamically selects the threshold that maximizes the F1 score 
    using the precision-recall curve.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    
    # Calculate F1 scores for each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    
    # Ignore the last element of precisions and recalls (which doesn't have a corresponding threshold)
    best_idx = np.argmax(f1_scores[:-1])
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    logger.info(f"Best threshold found: {best_threshold:.4f} (Max F1: {best_f1:.4f})")
    
    return float(best_threshold)
