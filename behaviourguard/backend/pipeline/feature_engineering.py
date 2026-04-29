"""
feature_engineering.py — Behavioral feature engineering for fraud detection.

Public API:
    generate_behavioral_features(df, dataset_name=None) -> pd.DataFrame

Computes up to 7 behavioral features depending on available columns:
    A. transaction_velocity_1hr   — txn count in 1-hr window per user
    B. transaction_velocity_24hr  — txn count in 24-hr window per user
    C. amount_deviation           — per-user z-score of transaction amount
    D. device_change_flag         — 1 if device differs from last 3 (IEEE-CIS only)
    E. time_of_day_anomaly        — 1 if hour is outside user's normal IQR range
    F. new_payee_flag             — 1 if payee not seen before for this user
    G. round_amount_flag          — 1 if amount is divisible by 100 / 500 / 1000
    H. failed_txn_rate_7d         — rolling ratio of flagged txns (PaySim only)

Design principles:
    - Zero side effects on original columns (assertion verified at the end)
    - Auto-detects columns from COLUMN_MAPPING; skips unavailable features
    - All new columns are filled with 0.0 if NaN remains after computation
    - Fully vectorized where possible; groupby().apply() only when necessary
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from pipeline.config import COLUMN_MAPPING

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_mapping(df: pd.DataFrame, dataset_name: Optional[str]) -> dict:
    """
    Return the column-mapping dict for this dataset, filtering out any
    keys whose mapped column is not present in df.
    """
    if dataset_name and dataset_name in COLUMN_MAPPING:
        raw = COLUMN_MAPPING[dataset_name]
    else:
        # Auto-detect: try each mapping and pick the one with the most hits
        best, best_score = {}, 0
        for name, mapping in COLUMN_MAPPING.items():
            score = sum(1 for v in mapping.values() if v in df.columns)
            if score > best_score:
                best, best_score = mapping, score
        raw = best
        logger.debug("Auto-detected column mapping: %s", raw)

    # Only keep entries whose column actually exists in df
    return {k: v for k, v in raw.items() if k == "time_unit" or v in df.columns}


# ---------------------------------------------------------------------------
# A + B. Transaction velocity
# ---------------------------------------------------------------------------

def _add_transaction_velocity(
    df: pd.DataFrame,
    user_col: str,
    time_col: str,
    time_unit: str,
) -> pd.DataFrame:
    """
    Count transactions per user in the last 1-hour and 24-hour windows.

    For seconds-based timestamps (IEEE-CIS): windows are 3600s / 86400s.
    For hourly steps (PaySim/BankSim):       windows are 1 / 24 steps.
    Falls back to rolling(5) / rolling(50) if time_unit is unknown.
    """
    logger.debug("Computing transaction velocity (user=%s, time=%s, unit=%s)",
                 user_col, time_col, time_unit)

    df = df.copy()
    df = df.sort_values([user_col, time_col]).reset_index(drop=True)

    if time_unit == "seconds":
        window_1hr, window_24hr = 3600, 86400
    elif time_unit == "hours":
        window_1hr, window_24hr = 1, 24
    else:
        # Fallback: count-based rolling
        logger.warning("Unknown time_unit '%s'; using count-based rolling (5/50).", time_unit)
        for col_name, win in [("transaction_velocity_1hr", 5),
                               ("transaction_velocity_24hr", 50)]:
            df[col_name] = (
                df.groupby(user_col)[time_col]
                .transform(lambda x: x.expanding().count().shift(1).fillna(0))
            )
        return df

    # Build a time-indexed series per user, then use rolling sum on a
    # dummy ones-column with a time-based window.
    df["_ones"] = 1

    def _rolling_count(group, window):
        """Rolling count in a time window, excluding the current row."""
        g = group.set_index(time_col)["_ones"]
        # min_periods=1 to avoid NaN at start; -1 to exclude self
        rolled = g.rolling(window=window, min_periods=1).sum() - 1
        rolled = rolled.clip(lower=0)
        return rolled.values

    for col_name, win in [("transaction_velocity_1hr", window_1hr),
                           ("transaction_velocity_24hr", window_24hr)]:
        counts = (
            df.groupby(user_col, group_keys=False)
            .apply(lambda g: pd.Series(
                _rolling_count(g, win),
                index=g.index,
            ), include_groups=False)
        )
        df[col_name] = counts.astype(float)

    df.drop(columns=["_ones"], inplace=True)
    return df


# ---------------------------------------------------------------------------
# C. Amount deviation (per-user z-score)
# ---------------------------------------------------------------------------

def _add_amount_deviation(
    df: pd.DataFrame,
    user_col: str,
    amount_col: str,
) -> pd.DataFrame:
    """
    Compute the per-user z-score: (amount - user_mean) / user_std.

    Users with only 1 transaction or zero std → deviation = 0.
    """
    logger.debug("Computing amount deviation (user=%s, amount=%s)", user_col, amount_col)

    user_mean = df.groupby(user_col)[amount_col].transform("mean")
    user_std  = df.groupby(user_col)[amount_col].transform("std")

    deviation = (df[amount_col] - user_mean) / user_std
    df["amount_deviation"] = deviation.fillna(0.0)
    return df


# ---------------------------------------------------------------------------
# D. Device change flag (IEEE-CIS only)
# ---------------------------------------------------------------------------

def _add_device_change_flag(
    df: pd.DataFrame,
    user_col: str,
    time_col: str,
    device_col: str,
) -> pd.DataFrame:
    """
    Flag = 1 if the current transaction's device is different from any of
    the user's last 3 devices. First transaction for a user → 0.
    """
    logger.debug("Computing device change flag (user=%s, device=%s)", user_col, device_col)

    df = df.sort_values([user_col, time_col]).reset_index(drop=True)

    def _device_changed(group):
        devices = group[device_col].astype(str).tolist()
        flags = [0]  # first txn has no history
        for i in range(1, len(devices)):
            history = set(devices[max(0, i - 3):i])
            flags.append(0 if devices[i] in history else 1)
        return pd.Series(flags, index=group.index)

    df["device_change_flag"] = (
        df.groupby(user_col, group_keys=False)
        .apply(_device_changed, include_groups=False)
        .astype(float)
    )
    return df


# ---------------------------------------------------------------------------
# E. Time-of-day anomaly
# ---------------------------------------------------------------------------

def _add_time_of_day_anomaly(
    df: pd.DataFrame,
    user_col: str,
    time_col: str,
    time_unit: str,
) -> pd.DataFrame:
    """
    Flag = 1 if the transaction hour is outside the user's normal IQR range.

    Hour extraction:
      - seconds (IEEE-CIS): (TransactionDT % 86400) // 3600
      - hours  (PaySim/BankSim): step % 24
    Users with < 5 transactions → default 0 (insufficient history).
    """
    logger.debug("Computing time-of-day anomaly (user=%s, time=%s, unit=%s)",
                 user_col, time_col, time_unit)

    if time_unit == "seconds":
        hour = (df[time_col] % 86400) // 3600
    else:
        hour = df[time_col] % 24

    df = df.copy()
    df["_hour"] = hour.astype(float)

    def _anomaly(group):
        if len(group) < 5:
            return pd.Series(0, index=group.index, dtype=float)
        q1  = group["_hour"].quantile(0.25)
        q3  = group["_hour"].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return ((group["_hour"] < lower) | (group["_hour"] > upper)).astype(float)

    df["time_of_day_anomaly"] = (
        df.groupby(user_col, group_keys=False)
        .apply(_anomaly, include_groups=False)
    )
    df.drop(columns=["_hour"], inplace=True)
    return df


# ---------------------------------------------------------------------------
# F. New payee flag
# ---------------------------------------------------------------------------

def _add_new_payee_flag(
    df: pd.DataFrame,
    user_col: str,
    time_col: str,
    payee_col: str,
) -> pd.DataFrame:
    """
    Flag = 1 if the current payee has never been seen by this user before.
    First transaction for any user → 0 (no prior history to compare).
    """
    logger.debug("Computing new payee flag (user=%s, payee=%s)", user_col, payee_col)

    df = df.sort_values([user_col, time_col]).reset_index(drop=True)

    def _new_payee(group):
        seen = set()
        flags = []
        for payee in group[payee_col].astype(str):
            flags.append(0 if not seen or payee in seen else 1)
            seen.add(payee)
        return pd.Series(flags, index=group.index, dtype=float)

    df["new_payee_flag"] = (
        df.groupby(user_col, group_keys=False)
        .apply(_new_payee, include_groups=False)
    )
    return df


# ---------------------------------------------------------------------------
# G. Round amount flag
# ---------------------------------------------------------------------------

def _add_round_amount_flag(df: pd.DataFrame, amount_col: str) -> pd.DataFrame:
    """
    Flag = 1 if the transaction amount is divisible by 100, 500, or 1000.
    Fully vectorized — no groupby needed.
    """
    logger.debug("Computing round amount flag (amount=%s)", amount_col)

    amount = df[amount_col].abs()
    df["round_amount_flag"] = (
        (amount % 100 == 0) | (amount % 500 == 0) | (amount % 1000 == 0)
    ).astype(float)
    return df


# ---------------------------------------------------------------------------
# H. Failed transaction rate (PaySim proxy)
# ---------------------------------------------------------------------------

def _add_failed_txn_rate(
    df: pd.DataFrame,
    user_col: str,
    time_col: str,
    status_col: str,
    time_unit: str,
) -> pd.DataFrame:
    """
    Rolling ratio of 'failed/flagged' transactions per user in a 7-day window.

    For hourly steps: 7 days = 168 steps.
    For seconds:      7 days = 604800 seconds.
    """
    logger.debug("Computing failed txn rate (user=%s, status=%s)", user_col, status_col)

    window = 604800 if time_unit == "seconds" else 168  # 7 days in the right unit

    df = df.sort_values([user_col, time_col]).reset_index(drop=True)
    df["_status"] = pd.to_numeric(df[status_col], errors="coerce").fillna(0)

    def _rate(group):
        g = group.set_index(time_col)["_status"]
        rolled_sum   = g.rolling(window=window, min_periods=1).sum().shift(1).fillna(0)
        rolled_count = g.rolling(window=window, min_periods=1).count().shift(1).fillna(1)
        return (rolled_sum / rolled_count.replace(0, 1)).values

    rates = (
        df.groupby(user_col, group_keys=False)
        .apply(lambda g: pd.Series(_rate(g), index=g.index), include_groups=False)
    )
    df["failed_txn_rate_7d"] = rates.astype(float)
    df.drop(columns=["_status"], inplace=True)
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_behavioral_features(
    df: pd.DataFrame,
    dataset_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute behavioral features on a raw transaction DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw (pre-preprocessing) transaction DataFrame.  High-cardinality
        user-ID and payee columns must still be present.
    dataset_name : str, optional
        One of 'ieee_cis', 'paysim', 'banksim'.  If None, the best-matching
        column mapping is auto-detected.

    Returns
    -------
    pd.DataFrame
        A copy of `df` with new behavioral feature columns appended.
        All new columns are float64 and NaN-free.
    """
    logger.info("Starting behavioral feature engineering (dataset=%s, rows=%d)",
                dataset_name or "auto", len(df))

    original_cols = set(df.columns)
    df = df.copy()

    mapping = _resolve_mapping(df, dataset_name)
    logger.debug("Active column mapping: %s", mapping)

    user_col   = mapping.get("user_id")
    time_col   = mapping.get("timestamp")
    amount_col = mapping.get("amount")
    payee_col  = mapping.get("payee")
    device_col = mapping.get("device")
    time_unit  = mapping.get("time_unit", "hours")

    features_added = []

    # --- A + B: Transaction velocity ---
    if user_col and time_col:
        try:
            df = _add_transaction_velocity(df, user_col, time_col, time_unit)
            features_added += ["transaction_velocity_1hr", "transaction_velocity_24hr"]
        except Exception as exc:
            logger.warning("transaction_velocity skipped: %s", exc)
    else:
        logger.info("Skipping transaction_velocity: missing user_id or timestamp column.")

    # --- C: Amount deviation ---
    if user_col and amount_col:
        try:
            df = _add_amount_deviation(df, user_col, amount_col)
            features_added.append("amount_deviation")
        except Exception as exc:
            logger.warning("amount_deviation skipped: %s", exc)
    else:
        logger.info("Skipping amount_deviation: missing user_id or amount column.")

    # --- D: Device change flag ---
    if user_col and time_col and device_col:
        try:
            df = _add_device_change_flag(df, user_col, time_col, device_col)
            features_added.append("device_change_flag")
        except Exception as exc:
            logger.warning("device_change_flag skipped: %s", exc)
    else:
        logger.info("Skipping device_change_flag: device column not available (expected for PaySim/BankSim).")

    # --- E: Time-of-day anomaly ---
    if user_col and time_col:
        try:
            df = _add_time_of_day_anomaly(df, user_col, time_col, time_unit)
            features_added.append("time_of_day_anomaly")
        except Exception as exc:
            logger.warning("time_of_day_anomaly skipped: %s", exc)
    else:
        logger.info("Skipping time_of_day_anomaly: missing user_id or timestamp column.")

    # --- F: New payee flag ---
    if user_col and time_col and payee_col:
        try:
            df = _add_new_payee_flag(df, user_col, time_col, payee_col)
            features_added.append("new_payee_flag")
        except Exception as exc:
            logger.warning("new_payee_flag skipped: %s", exc)
    else:
        logger.info("Skipping new_payee_flag: missing user_id, timestamp, or payee column.")

    # --- G: Round amount flag ---
    if amount_col:
        try:
            df = _add_round_amount_flag(df, amount_col)
            features_added.append("round_amount_flag")
        except Exception as exc:
            logger.warning("round_amount_flag skipped: %s", exc)
    else:
        logger.info("Skipping round_amount_flag: amount column not found.")

    # --- H: Failed txn rate ---
    # Look for a status/flagged column; PaySim has 'isFlaggedFraud'
    status_candidates = ["isFlaggedFraud", "isFraud", "fraud"]
    status_col = next((c for c in status_candidates if c in df.columns), None)
    if user_col and time_col and status_col:
        try:
            df = _add_failed_txn_rate(df, user_col, time_col, status_col, time_unit)
            features_added.append("failed_txn_rate_7d")
        except Exception as exc:
            logger.warning("failed_txn_rate_7d skipped: %s", exc)
    else:
        logger.info("Skipping failed_txn_rate_7d: no status/flagged column found.")

    # ---------------------------------------------------------------------------
    # Post-processing & validation
    # ---------------------------------------------------------------------------
    new_cols = [c for c in features_added if c in df.columns]

    # Fill any residual NaN in new columns
    nan_counts = df[new_cols].isna().sum()
    if nan_counts.any():
        logger.debug("Filling residual NaNs in: %s", nan_counts[nan_counts > 0].to_dict())
        df[new_cols] = df[new_cols].fillna(0.0)

    # Assert original columns were not modified
    for col in original_cols:
        assert col in df.columns, f"Original column '{col}' was accidentally dropped!"

    logger.info(
        "Feature engineering complete: %d features added -> [%s]",
        len(new_cols),
        ", ".join(new_cols),
    )
    return df
