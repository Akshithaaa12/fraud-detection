import numpy as np

def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """
    Min-max scaling to strictly bound scores to [0, 1].
    Handles edge case where max == min.
    """
    min_val = np.min(scores)
    max_val = np.max(scores)
    
    if max_val == min_val:
        return np.zeros_like(scores)
        
    return (scores - min_val) / (max_val - min_val)

def combine_scores(if_scores: np.ndarray, xgb_probs: np.ndarray, method: str = "weighted", 
                   alpha: float = 0.5, if_threshold: float = None, xgb_threshold: float = None) -> np.ndarray:
    """
    Combines Isolation Forest anomaly scores and XGBoost probabilities.
    
    Methods:
    - "weighted": final_score = alpha * normalized_if_score + (1 - alpha) * xgb_prob
    - "rule": if (if_score > if_threshold) AND (xgb_prob > xgb_threshold) => 1 else 0
    """
    if method == "weighted":
        normalized_if = normalize_scores(if_scores)
        final_score = alpha * normalized_if + (1.0 - alpha) * xgb_probs
        return final_score
        
    elif method == "rule":
        if if_threshold is None or xgb_threshold is None:
            raise ValueError("Both if_threshold and xgb_threshold must be provided for rule-based combination.")
            
        labels = ((if_scores > if_threshold) & (xgb_probs > xgb_threshold)).astype(int)
        return labels
        
    else:
        raise ValueError(f"Unknown combination method: {method}")

def hybrid_predict(final_scores: np.ndarray, threshold: float) -> np.ndarray:
    """
    Converts final combined scores to binary labels.
    """
    return (final_scores >= threshold).astype(int)
