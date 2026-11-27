"""
Master Orchestrator for the Copper Quantitative Forecasting Pipeline.
"""

import argparse
from datetime import datetime
import sys
import time

from src.features.engineer_features import run_feature_engineering
from src.features.harmonize import run_harmonization
from src.ingestion.cftc_cot import run_cot_ingestion
from src.ingestion.macro_fred import run_macro_ingestion
from src.ingestion.market_data import run_market_ingestion
from src.ingestion.warehouse_inventory import run_warehouse_ingestion
from src.models.train import run_training_pipeline


def run_pipeline(retrain: bool = False, skip_ingestion: bool = False):
    start_time = time.time()
    print("================================================================================")
    print(f" COPPER QUANT PIPELINE EXECUTION - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("================================================================================")

    if not skip_ingestion:
        print("\n>>> PHASE 1: DATA INGESTION")
        print("--------------------------------------------------------------------------------")
        run_market_ingestion()
        run_macro_ingestion()
        run_cot_ingestion()
        run_warehouse_ingestion()
    else:
        print("\n>>> Skipping Ingestion (Using cached raw Parquet files)...")

    print("\n>>> PHASE 2: HARMONIZATION & FEATURE ENGINEERING")
    print("--------------------------------------------------------------------------------")
    run_harmonization()
    run_feature_engineering()

    if retrain:
        print("\n>>> PHASE 3: MODEL TRAINING & OUT-OF-FOLD EVALUATION")
        print("--------------------------------------------------------------------------------")
        run_training_pipeline()

    print("--------------------------------------------------------------------------------")

    elapsed = time.time() - start_time
    print(f"[+] Complete pipeline executed successfully in {elapsed:.2f} seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Copper Quantitative Forecasting Pipeline")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain LightGBM models on updated data before running inference",
    )
    parser.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Skip API/web ingestion and rebuild features from existing raw files",
    )

    args = parser.parse_args()
    run_pipeline(retrain=args.retrain, skip_ingestion=args.skip_ingestion)
