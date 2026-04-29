"""
data_loader.py — Functions to load IEEE-CIS, PaySim, and BankSim datasets.

Each function reads raw CSV(s) from disk, performs minimal validation,
and returns a pandas DataFrame ready for preprocessing.
"""

import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# IEEE-CIS Fraud Detection dataset
# ---------------------------------------------------------------------------

def load_ieee_data(
    transaction_path: str,
    identity_path: str,
    nrows: int | None = None,
) -> pd.DataFrame:
    """
    Load the IEEE-CIS dataset by merging transaction and identity tables.

    Parameters
    ----------
    transaction_path : str
        Path to `train_transaction.csv`.
    identity_path : str
        Path to `train_identity.csv`.
    nrows : int or None
        If set, only read the first *nrows* rows from the transaction file
        (useful for development / memory-constrained environments).

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with all transaction rows; identity columns are
        NaN for transactions without a matching identity record.
    """
    # --- Validate paths ---
    if not os.path.exists(transaction_path):
        raise FileNotFoundError(f"Transaction file not found: {transaction_path}")
    if not os.path.exists(identity_path):
        raise FileNotFoundError(f"Identity file not found: {identity_path}")

    logger.info("Loading IEEE-CIS transaction data from %s", transaction_path)
    df_txn = pd.read_csv(transaction_path, nrows=nrows)
    logger.info("  Transactions loaded: %s rows, %s columns", *df_txn.shape)

    logger.info("Loading IEEE-CIS identity data from %s", identity_path)
    df_id = pd.read_csv(identity_path)
    logger.info("  Identity loaded: %s rows, %s columns", *df_id.shape)

    # --- Merge on TransactionID (left join keeps all transactions) ---
    logger.info("Merging on TransactionID (left join)...")
    df_merged = pd.merge(df_txn, df_id, on="TransactionID", how="left")
    logger.info(
        "  Merged dataset: %s rows, %s columns", *df_merged.shape
    )

    return df_merged


# ---------------------------------------------------------------------------
# PaySim synthetic dataset
# ---------------------------------------------------------------------------

def load_paysim_data(
    path: str,
    nrows: int | None = None,
) -> pd.DataFrame:
    """
    Load the PaySim dataset.

    Parameters
    ----------
    path : str
        Path to the PaySim CSV file.
    nrows : int or None
        If set, only read the first *nrows* rows.

    Returns
    -------
    pd.DataFrame
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"PaySim file not found: {path}")

    logger.info("Loading PaySim data from %s", path)
    df = pd.read_csv(path, nrows=nrows)
    logger.info("  PaySim loaded: %s rows, %s columns", *df.shape)

    return df


# ---------------------------------------------------------------------------
# BankSim dataset
# ---------------------------------------------------------------------------

def load_banksim_data(
    path: str,
    nrows: int | None = None,
) -> pd.DataFrame:
    """
    Load the BankSim dataset.

    Parameters
    ----------
    path : str
        Path to `bs140513_032310.csv`.
    nrows : int or None
        If set, only read the first *nrows* rows.

    Returns
    -------
    pd.DataFrame
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"BankSim file not found: {path}")

    logger.info("Loading BankSim data from %s", path)
    # BankSim CSV uses comma separator by default; some versions use
    # single-quote strings — read with quotechar="'" to handle both.
    df = pd.read_csv(path, quotechar="'", nrows=nrows)
    logger.info("  BankSim loaded: %s rows, %s columns", *df.shape)

    return df
