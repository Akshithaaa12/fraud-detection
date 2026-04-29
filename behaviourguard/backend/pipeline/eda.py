"""
eda.py — Exploratory Data Analysis utilities.

Produces:
  - Class imbalance summary
  - Missing value report
  - Basic descriptive statistics
  - (Optional) ydata-profiling HTML report
"""

import logging
import os

import pandas as pd

from . import config

logger = logging.getLogger(__name__)


def _class_imbalance(df: pd.DataFrame, target_column: str) -> dict:
    """Compute class counts and percentages for the target column."""
    if target_column not in df.columns:
        logger.warning("Target column '%s' not in DataFrame.", target_column)
        return {}

    counts = df[target_column].value_counts()
    total = len(df)
    imbalance = {
        "class_counts": counts.to_dict(),
        "class_percentages": (counts / total * 100).round(2).to_dict(),
        "imbalance_ratio": round(counts.min() / counts.max(), 6) if counts.max() > 0 else 0,
    }

    logger.info("Class distribution:")
    for cls, cnt in counts.items():
        logger.info("  Class %s : %d  (%.2f%%)", cls, cnt, cnt / total * 100)
    logger.info("  Imbalance ratio (min/max): %.6f", imbalance["imbalance_ratio"])

    return imbalance


def _missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of columns with any missing values, sorted desc."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    missing_df = pd.DataFrame({
        "missing_count": missing,
        "missing_pct": (missing / len(df) * 100).round(2),
    })

    if missing_df.empty:
        logger.info("No missing values found.")
    else:
        logger.info("Columns with missing values: %d", len(missing_df))

    return missing_df


def _basic_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for numeric columns."""
    stats = df.describe().T
    logger.info("Basic statistics computed for %d numeric columns.", len(stats))
    return stats


def _generate_profile_report(df, dataset_name, output_dir):
    """Attempt to generate a ydata-profiling HTML report."""
    try:
        from ydata_profiling import ProfileReport
    except ImportError:
        logger.info("ydata-profiling not installed -- skipping profile report.")
        return None

    logger.info("Generating ydata-profiling report for '%s'...", dataset_name)
    profile = ProfileReport(df, title=f"{dataset_name} - EDA Profile", minimal=True)
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, f"{dataset_name}_profile.html")
    profile.to_file(out)
    logger.info("Profile report saved to %s", out)
    return out


def run_eda(df, target_column, dataset_name="dataset", generate_profile=True):
    """
    Run exploratory data analysis on a DataFrame.

    Returns dict with keys: class_imbalance, missing_summary,
    basic_statistics, profile_report_path.
    """
    logger.info("=" * 60)
    logger.info("EDA -- %s  |  %s rows x %s cols", dataset_name, *df.shape)
    logger.info("=" * 60)

    imbalance = _class_imbalance(df, target_column)
    missing = _missing_summary(df)
    stats = _basic_statistics(df)

    profile_path = None
    if generate_profile:
        profile_path = _generate_profile_report(df, dataset_name, config.OUTPUT_DIR)

    return {
        "class_imbalance": imbalance,
        "missing_summary": missing,
        "basic_statistics": stats,
        "profile_report_path": profile_path,
    }
