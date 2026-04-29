"""
feature_selection.py — Select the most informative and interpretable features.

Two-stage process:
  1. Rank all features by mutual information with the target → keep top K₁.
  2. From those K₁, prefer features whose names match known interpretable
     patterns → keep top K₂.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from . import config

logger = logging.getLogger(__name__)


def _is_interpretable(feature_name: str) -> bool:
    """
    Return True if *feature_name* matches any of the manually curated
    interpretable patterns defined in config.INTERPRETABLE_PATTERNS.
    """
    name_lower = feature_name.lower()
    for pattern in config.INTERPRETABLE_PATTERNS:
        if pattern.lower() in name_lower:
            return True
    return False


def select_features(
    df: pd.DataFrame,
    target_column: str,
    top_k_mi: int = config.TOP_K_MI,
    top_k_final: int = config.TOP_K_FINAL,
) -> list[str]:
    """
    Select the most relevant and interpretable features.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame (all numeric, no missing values).
    target_column : str
        Name of the binary target column.
    top_k_mi : int
        Number of features to keep after mutual-information ranking.
    top_k_final : int
        Number of features to keep after the interpretability filter.

    Returns
    -------
    list[str]
        Ordered list of selected feature names.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")

    # --- Separate features and target ---
    feature_cols = [c for c in df.columns if c != target_column]
    X = df[feature_cols]
    y = df[target_column]

    logger.info("Computing mutual information for %d features...", len(feature_cols))

    # mutual_info_classif needs finite values — fill any remaining edge cases
    X_clean = X.fillna(0)

    mi_scores = mutual_info_classif(
        X_clean, y, discrete_features="auto", random_state=42, n_neighbors=5,
    )

    # Build a ranked Series
    mi_series = pd.Series(mi_scores, index=feature_cols).sort_values(ascending=False)

    # --- Stage 1: top K₁ by mutual information ---
    top_mi_features = mi_series.head(top_k_mi).index.tolist()
    logger.info(
        "Top %d MI features (first 10): %s",
        top_k_mi,
        top_mi_features[:10],
    )

    # --- Stage 2: prefer interpretable features ---
    interpretable = [f for f in top_mi_features if _is_interpretable(f)]
    non_interpretable = [f for f in top_mi_features if not _is_interpretable(f)]

    # Fill up to top_k_final: interpretable first, then remaining by MI rank
    selected = interpretable[:top_k_final]
    remaining_slots = top_k_final - len(selected)
    if remaining_slots > 0:
        selected.extend(non_interpretable[:remaining_slots])

    # If we still don't have enough (unlikely), pad from MI list
    if len(selected) < top_k_final:
        for f in top_mi_features:
            if f not in selected:
                selected.append(f)
            if len(selected) >= top_k_final:
                break

    logger.info("Final %d selected features: %s", len(selected), selected)

    return selected
