"""
run_data_pipeline.py — Main orchestration script for the data pipeline.

Usage (from the backend/ directory):
    python -m pipeline.run_data_pipeline
    python -m pipeline.run_data_pipeline --sample 100000
    python -m pipeline.run_data_pipeline --datasets banksim
    python -m pipeline.run_data_pipeline --skip-features   # disable behavioral features

This script:
  1. Loads each dataset via data_loader
  2. Engineers behavioral features on raw data  (Phase 2)
  3. Runs EDA on raw data
  4. Preprocesses each dataset
  5. Runs feature selection
  6. Saves cleaned DataFrames to output/
"""

import argparse
import logging
import os
import sys
import time

import pandas as pd

from pipeline import config
from pipeline.data_loader import load_ieee_data, load_paysim_data, load_banksim_data
from pipeline.preprocessing import preprocess_dataframe
from pipeline.feature_selection import select_features
from pipeline.eda import run_eda
from pipeline.feature_engineering import generate_behavioral_features


def setup_logging():
    """Configure root logger with timestamp and level."""
    logging.basicConfig(
        level=logging.INFO,
        format=config.LOG_FORMAT,
        datefmt=config.LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run the fraud-detection data pipeline.")
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Limit each dataset to this many rows (for fast dev runs).",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=["ieee_cis", "paysim", "banksim"],
        choices=["ieee_cis", "paysim", "banksim"],
        help="Which datasets to process (default: all three).",
    )
    parser.add_argument(
        "--skip-profile", action="store_true",
        help="Skip ydata-profiling report generation.",
    )
    parser.add_argument(
        "--skip-features", action="store_true",
        help="Skip behavioral feature engineering (Phase 2).",
    )
    return parser.parse_args()


def process_dataset(name, df_raw, target_col, args, logger):
    """Run the full pipeline for a single dataset."""
    step_start = time.time()

    # --- Phase 2: Behavioral feature engineering (on raw data) ---
    # Must run BEFORE preprocessing so that high-cardinality columns
    # (nameOrig, nameDest, customer, merchant) are still available.
    if not args.skip_features:
        logger.info("Engineering behavioral features for %s...", name)
        df_raw = generate_behavioral_features(df_raw, dataset_name=name)
    else:
        logger.info("Skipping behavioral feature engineering for %s.", name)

    # --- EDA on raw data ---
    logger.info("Running EDA on raw %s data...", name)
    eda_results = run_eda(
        df_raw, target_col, dataset_name=f"{name}_raw",
        generate_profile=not args.skip_profile,
    )

    # --- Preprocess ---
    logger.info("Preprocessing %s...", name)
    df_clean = preprocess_dataframe(df_raw, target_column=target_col)

    # --- Feature selection ---
    logger.info("Selecting features for %s...", name)
    try:
        selected = select_features(df_clean, target_column=target_col)
        logger.info("Selected %d features for %s.", len(selected), name)
    except Exception as e:
        logger.warning("Feature selection failed for %s: %s", name, e)
        selected = []

    # --- Save cleaned dataset ---
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(config.OUTPUT_DIR, f"{name}_cleaned.csv")
    df_clean.to_csv(out_path, index=False)
    logger.info("Saved cleaned dataset -> %s  (%d rows x %d cols)",
                 out_path, *df_clean.shape)

    # --- Save selected features list ---
    if selected:
        feat_path = os.path.join(config.OUTPUT_DIR, f"{name}_selected_features.txt")
        with open(feat_path, "w") as f:
            f.write("\n".join(selected))
        logger.info("Saved feature list -> %s", feat_path)

    elapsed = time.time() - step_start
    logger.info("[OK] %s complete in %.1f s", name, elapsed)

    return df_clean, selected, eda_results


def main():
    setup_logging()
    logger = logging.getLogger("pipeline")
    args = parse_args()

    logger.info("=" * 70)
    logger.info("  FRAUD DETECTION DATA PIPELINE -- Phase 1 + 2")
    logger.info("  Datasets : %s", ", ".join(args.datasets))
    logger.info("  Sample   : %s", args.sample or "ALL rows")
    logger.info("  Behavioral features: %s", "DISABLED" if args.skip_features else "ENABLED")
    logger.info("=" * 70)

    overall_start = time.time()
    results = {}

    # -----------------------------------------------------------------
    # IEEE-CIS
    # -----------------------------------------------------------------
    if "ieee_cis" in args.datasets:
        logger.info("\n>>> Loading IEEE-CIS dataset...")
        try:
            df = load_ieee_data(
                config.IEEE_CIS_PATHS["transaction"],
                config.IEEE_CIS_PATHS["identity"],
                nrows=args.sample,
            )
            results["ieee_cis"] = process_dataset(
                "ieee_cis", df, config.TARGET_COLUMNS["ieee_cis"], args, logger,
            )
        except FileNotFoundError as e:
            logger.error("Skipping IEEE-CIS: %s", e)

    # -----------------------------------------------------------------
    # PaySim
    # -----------------------------------------------------------------
    if "paysim" in args.datasets:
        logger.info("\n>>> Loading PaySim dataset...")
        try:
            df = load_paysim_data(config.PAYSIM_PATH, nrows=args.sample)
            results["paysim"] = process_dataset(
                "paysim", df, config.TARGET_COLUMNS["paysim"], args, logger,
            )
        except FileNotFoundError as e:
            logger.error("Skipping PaySim: %s", e)

    # -----------------------------------------------------------------
    # BankSim
    # -----------------------------------------------------------------
    if "banksim" in args.datasets:
        logger.info("\n>>> Loading BankSim dataset...")
        try:
            df = load_banksim_data(config.BANKSIM_PATH, nrows=args.sample)
            results["banksim"] = process_dataset(
                "banksim", df, config.TARGET_COLUMNS["banksim"], args, logger,
            )
        except FileNotFoundError as e:
            logger.error("Skipping BankSim: %s", e)

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    elapsed_total = time.time() - overall_start
    logger.info("\n" + "=" * 70)
    logger.info("  PIPELINE COMPLETE -- %.1f s total", elapsed_total)
    for name, (df_c, feats, _) in results.items():
        logger.info("    %-12s : %d rows x %d cols,  %d selected features",
                     name, *df_c.shape, len(feats))
    logger.info("  Output dir  : %s", os.path.abspath(config.OUTPUT_DIR))
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
