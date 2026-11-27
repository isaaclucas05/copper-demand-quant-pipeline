"""
Pipeline Configuration Settings.
Loads environment variables and sets path constants.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

# Base Project Root
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env
load_dotenv(BASE_DIR / ".env")

# Paths
DATA_RAW_DIR = BASE_DIR / os.getenv("DATA_RAW_DIR", "data/raw")
DATA_PROCESSED_DIR = BASE_DIR / os.getenv("DATA_PROCESSED_DIR", "data/processed")

# Ensure target storage directories exist
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# API Keys
FRED_API_KEY = os.getenv("FRED_API_KEY", "")

# Target Asset
TARGET_TICKER = "HG=F"  # COMEX Copper continuous contract

# Ticker Universe for Market Ingestion
MARKET_TICKERS = {
    # Target Commodity
    "copper": "HG=F",
    # Copper Miners & Producers
    "freeport": "FCX",
    "southern_copper": "SCCO",
    "copper_miners_etf": "COPX",
    # Macro Cross-Asset Proxies
    "us_dollar_index": "DX-Y.NYB",
    "gold": "GC=F",
    "crude_oil": "CL=F",
    "ten_year_yield": "^TNX",
}

MARKET_DATA_PARQUET = DATA_RAW_DIR / "market_prices.parquet"

# Macro Series Universe (FRED)
FRED_SERIES = {
    "us_industrial_production": "INDPRO",       # Monthly
    "us_m2_money_supply": "WM2NS",              # Weekly (or M2SL for Monthly)
    "fed_total_assets": "WALCL",                # Weekly
    "us_cpi": "CPIAUCSL",                       # Monthly
}

FRED_DATA_PARQUET = DATA_RAW_DIR / "macro_fred.parquet"

# CFTC COT Configuration
CFTC_COPPER_MARKET_CODE = "085692"  # COMEX COPPER - COMMODITY EXCHANGE INC.
CFTC_COT_PARQUET = DATA_RAW_DIR / "cftc_copper_cot.parquet"

# Warehouse Physical Inventory Configuration
LME_STOCKS_PARQUET = DATA_RAW_DIR / "lme_copper_stocks.parquet"

# Harmonized Master Table
MASTER_HARMONIZED_PARQUET = DATA_PROCESSED_DIR / "master_harmonized.parquet"

# Feature-Engineered Output Path
FEATURES_PARQUET = DATA_PROCESSED_DIR / "features_engineered.parquet"

# Model Persistence Directory
MODELS_DIR = BASE_DIR / "models_saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)