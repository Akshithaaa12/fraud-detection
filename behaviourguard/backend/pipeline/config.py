"""
config.py — Central configuration for the data pipeline.

Stores dataset paths, target column names, feature lists,
and tunable constants used across all pipeline modules.
"""

import os

# ---------------------------------------------------------------------------
# Directory paths
# ---------------------------------------------------------------------------

# Root of the backend package
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Root data directory (sibling to backend/)
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

# Output directory for cleaned datasets and reports
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ---------------------------------------------------------------------------
# Dataset file paths
# ---------------------------------------------------------------------------

IEEE_CIS_PATHS = {
    "transaction": os.path.join(DATA_DIR, "iee cis", "train_transaction.csv"),
    "identity": os.path.join(DATA_DIR, "iee cis", "train_identity.csv"),
}

PAYSIM_PATH = os.path.join(DATA_DIR, "paysim", "PS_20174392719_1491204439457_log.csv")

BANKSIM_PATH = os.path.join(DATA_DIR, "banksim", "bs140513_032310.csv")

UPI_2024_PATH = os.path.join(DATA_DIR, "upi 2024", "upi_transactions_2024.csv")

# ---------------------------------------------------------------------------
# Target columns per dataset
# ---------------------------------------------------------------------------

TARGET_COLUMNS = {
    "ieee_cis": "isFraud",
    "paysim": "isFraud",
    "banksim": "fraud",
    "upi_2024": "fraud_flag",
}

# ---------------------------------------------------------------------------
# Preprocessing constants
# ---------------------------------------------------------------------------

# Columns with more than this fraction of missing values are dropped
MISSING_THRESHOLD = 0.70

# Maximum unique values for a categorical column to be label-encoded.
# Columns exceeding this are dropped (likely free-text or ID columns).
MAX_CATEGORICAL_CARDINALITY = 50

# ---------------------------------------------------------------------------
# Feature selection constants
# ---------------------------------------------------------------------------

# Number of top features selected by mutual information
TOP_K_MI = 30

# Final number of interpretable features to keep
TOP_K_FINAL = 20

# Manually curated list of interpretable feature name prefixes / substrings.
# Features matching these patterns are preferred during the interpretability
# filtering step in feature_selection.select_features().
INTERPRETABLE_PATTERNS = [
    # IEEE-CIS interpretable columns
    "TransactionAmt", "TransactionDT", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2",
    "P_emaildomain", "R_emaildomain",
    "DeviceType", "DeviceInfo",
    # PaySim interpretable columns
    "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest", "type", "step",
    # BankSim interpretable columns
    "amount", "category", "age", "gender",
    "customer", "merchant", "zipcodeOri", "zipMerchant",
    # UPI 2024 interpretable columns
    "amount (INR)", "transaction type", "merchant_category",
    "sender_bank", "receiver_bank", "device_type", "network_type",
]

# ---------------------------------------------------------------------------
# Column mappings per dataset (for behavioral feature engineering)
# ---------------------------------------------------------------------------

COLUMN_MAPPING = {
    "ieee_cis": {
        "user_id": "card1",            # best proxy for user identity
        "timestamp": "TransactionDT",  # seconds since reference point
        "amount": "TransactionAmt",
        "payee": "P_emaildomain",      # recipient email domain as proxy
        "device": "DeviceType",        # from identity merge
        "time_unit": "seconds",        # TransactionDT is in seconds
    },
    "paysim": {
        "user_id": "nameOrig",         # sender account name
        "timestamp": "step",           # 1 step = 1 hour
        "amount": "amount",
        "payee": "nameDest",           # destination account
        "time_unit": "hours",          # step is hourly
    },
    "banksim": {
        "user_id": "customer",         # customer ID string
        "timestamp": "step",           # integer time step
        "amount": "amount",
        "payee": "merchant",           # merchant name
        "time_unit": "hours",          # step is hourly
    },
    "upi_2024": {
        "user_id": "device_type",      # proxy since no real user ID
        "timestamp": "timestamp",      # will be converted to seconds
        "amount": "amount (INR)",
        "payee": "merchant_category",
        "device": "device_type",
        "time_unit": "seconds",
    },
}

# Names of all behavioral features that may be generated
BEHAVIORAL_FEATURE_NAMES = [
    "transaction_velocity_1hr",
    "transaction_velocity_24hr",
    "amount_deviation",
    "device_change_flag",
    "time_of_day_anomaly",
    "new_payee_flag",
    "round_amount_flag",
    "failed_txn_rate_7d",
]

# Final selected feature list — populated after running feature selection.
# Can be overridden manually for reproducibility.
SELECTED_FEATURES: list[str] = []

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
