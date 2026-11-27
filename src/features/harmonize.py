"""
Data harmonization engine.
Aligns multi-frequency market, macro, inventory, and positioning data
onto a unified trading calendar without lookahead bias.
"""

from datetime import timedelta
from pathlib import Path
import sys
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import (
    CFTC_COT_PARQUET,
    FRED_DATA_PARQUET,
    LME_STOCKS_PARQUET,
    MARKET_DATA_PARQUET,
    MASTER_HARMONIZED_PARQUET,
)


def load_and_pivot_market_data() -> pl.DataFrame:
    """
    Loads raw market prices and pivots long-form asset records into wide columns.
    Uses COMEX Copper (HG=F / 'copper') as the anchor calendar.
    """
    df = pl.read_parquet(MARKET_DATA_PARQUET)

    # Filter out empty records
    df = df.filter(pl.col("close").is_not_null())

    # Pivot close prices by asset_id
    pivoted_close = df.pivot(
        on="asset_id",
        index="date",
        values="close",
    ).sort("date")

    # Rename close columns with prefix
    rename_close = {col: f"{col}_close" for col in pivoted_close.columns if col != "date"}
    pivoted_close = pivoted_close.rename(rename_close)

    # Pivot volume specifically for copper
    copper_vol = (
        df.filter(pl.col("asset_id") == "copper")
        .select(["date", pl.col("volume").alias("copper_volume")])
        .sort("date")
    )

    base = pivoted_close.join(copper_vol, on="date", how="left")
    # Base must have copper close available
    return base.filter(pl.col("copper_close").is_not_null())


def load_and_lag_cot_data() -> pl.DataFrame:
    """
    Loads CFTC positioning and applies an institutional 3-day lag.
    CFTC calculates Tuesday positions but releases data Friday at 15:30 ET.
    Adding 3 days prevents lookahead bias during backtests.
    """
    df = pl.read_parquet(CFTC_COT_PARQUET)
    
    # Apply publication lag (Tuesday report date + 3 days -> Friday publication)
    df_lagged = df.with_columns(
        (pl.col("date") + pl.duration(days=3)).alias("available_date")
    ).sort("available_date")

    return df_lagged.drop("date").rename({"available_date": "date"})


def load_and_pivot_fred_data() -> pl.DataFrame:
    """
    Loads raw FRED series and pivots into wide columns.
    Applies standard reporting delay (7 days for weekly, 20 days for monthly)
    to reflect real-world release publication schedules.
    """
    df = pl.read_parquet(FRED_DATA_PARQUET)

    # Apply conservative publication lag to avoid point-in-time leakage
    # Weekly series lag 7 days; monthly series (INDPRO, CPI) lag 20 days
    df_lagged = df.with_columns(
        pl.when(pl.col("series_id").is_in(["INDPRO", "CPIAUCSL"]))
        .then(pl.col("date") + pl.duration(days=20))
        .otherwise(pl.col("date") + pl.duration(days=7))
        .alias("available_date")
    )

    pivoted = df_lagged.pivot(
        on="series_name",
        index="available_date",
        values="value",
    ).sort("available_date")

    return pivoted.rename({"available_date": "date"})


def build_harmonized_dataset() -> pl.DataFrame:
    """
    Merges market base timeline with COT, FRED, and LME stocks using as-of joins
    to strictly enforce causality and forward-fill values safely.
    """
    print("[*] Loading and structuring multi-frequency datasets...")
    market_df = load_and_pivot_market_data()
    cot_df = load_and_lag_cot_data()
    fred_df = load_and_pivot_fred_data()
    lme_df = pl.read_parquet(LME_STOCKS_PARQUET).sort("date")

    print("[*] Executing lookahead-safe alignment (join_asof)...")

    # 1. As-of join CFTC positioning onto market timeline
    aligned = market_df.join_asof(
        cot_df,
        on="date",
        strategy="backward",
    )

    # 2. As-of join FRED macroeconomic metrics onto market timeline
    aligned = aligned.join_asof(
        fred_df,
        on="date",
        strategy="backward",
    )

    # 3. As-of join LME warehouse physical inventory onto market timeline
    aligned = aligned.join_asof(
        lme_df,
        on="date",
        strategy="backward",
    )

    # Forward fill trailing micro-gaps for non-price series
    aligned = aligned.sort("date").fill_null(strategy="forward")

    # Drop early warm-up periods before overlapping coverage begins
    aligned = aligned.filter(pl.col("copper_close").is_not_null())

    return aligned


def run_harmonization() -> Path:
    """Entry point to compile and persist master harmonized table."""
    master = build_harmonized_dataset()
    MASTER_HARMONIZED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    master.write_parquet(MASTER_HARMONIZED_PARQUET, compression="zstd")
    print(f"[+] Successfully wrote {master.height} harmonized trading days with {len(master.columns)} columns to {MASTER_HARMONIZED_PARQUET}")
    return MASTER_HARMONIZED_PARQUET


if __name__ == "__main__":
    run_harmonization()