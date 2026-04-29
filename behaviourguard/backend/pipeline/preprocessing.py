"""
preprocessing.py — Clean and encode raw DataFrames for modelling.

Pipeline steps:
  1. Drop columns with > 70 % missing values
  2. Fill remaining numeric nulls with the column median
  3. Fill remaining categorical nulls with "unknown"
  4. Label-encode low-cardinality categorical columns
  5. Drop very-high-cardinality categorical columns (likely IDs / free text)
"""

import logging

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from . import config

logger = logging.getLogger(__name__)


def _drop_high_missing(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Drop columns whose fraction of null values exceeds *threshold*."""
    missing_frac = df.isnull().mean()
    cols_to_drop = missing_frac[missing_frac > threshold].index.tolist()

    if cols_to_drop:
        logger.info(
            "Dropping %d columns with >%.0f%% missing: %s",
            len(cols_to_drop),
            threshold * 100,
            cols_to_drop[:10],  # log first 10 to avoid spam
        )
        df = df.drop(columns=cols_to_drop)
    else:
        logger.info("No columns exceed the %.0f%% missing threshold.", threshold * 100)

    return df


def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill remaining nulls: median for numeric, 'unknown' for categorical."""
    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns

    if len(numeric_cols):
        medians = df[numeric_cols].median()
        df[numeric_cols] = df[numeric_cols].fillna(medians)
        logger.info("Filled missing values in %d numeric columns with median.", len(numeric_cols))

    if len(categorical_cols):
        df[categorical_cols] = df[categorical_cols].fillna("unknown")
        logger.info(
            "Filled missing values in %d categorical columns with 'unknown'.",
            len(categorical_cols),
        )

    return df


def _encode_categoricals(
    df: pd.DataFrame,
    max_cardinality: int,
) -> pd.DataFrame:
    """
    Label-encode categorical columns with ≤ *max_cardinality* unique values.
    Drop categorical columns that exceed *max_cardinality* (likely IDs).
    """
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    encoded_count = 0
    dropped = []

    for col in categorical_cols:
        nunique = df[col].nunique()

        if nunique <= max_cardinality:
            # Label-encode (fits entirely in memory, fast for low cardinality)
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoded_count += 1
        else:
            # Too many unique values — drop to keep pipeline efficient
            df = df.drop(columns=[col])
            dropped.append(col)

    if encoded_count:
        logger.info("Label-encoded %d categorical columns.", encoded_count)
    if dropped:
        logger.info(
            "Dropped %d high-cardinality categorical columns: %s",
            len(dropped),
            dropped[:10],
        )

    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess_dataframe(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline for a single DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame as returned by a data_loader function.
    target_column : str or None
        Name of the target / label column. If provided, this column is
        excluded from encoding and imputation so its original values
        are preserved.

    Returns
    -------
    pd.DataFrame
        Cleaned and encoded DataFrame, ready for feature selection
        or model training.
    """
    logger.info("=" * 60)
    logger.info("Starting preprocessing  |  Shape: %s rows x %s cols", *df.shape)
    logger.info("=" * 60)

    original_cols = df.shape[1]

    # Temporarily separate target to avoid transforming it
    target_series = None
    if target_column and target_column in df.columns:
        target_series = df[target_column].copy()
        df = df.drop(columns=[target_column])

    # Step 1 — Drop columns with too many missing values
    df = _drop_high_missing(df, threshold=config.MISSING_THRESHOLD)

    # Step 2 & 3 — Fill remaining missing values
    df = _fill_missing(df)

    # Step 4 & 5 — Encode / drop categorical columns
    df = _encode_categoricals(df, max_cardinality=config.MAX_CATEGORICAL_CARDINALITY)

    # Re-attach target column
    if target_series is not None:
        df[target_column] = target_series.values

    logger.info(
        "Preprocessing complete  |  %s -> %s columns  |  %s rows",
        original_cols,
        df.shape[1],
        df.shape[0],
    )

    return df
