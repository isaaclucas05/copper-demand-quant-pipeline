"""
Ingestion module for macroeconomic time series from FRED.
Uses fredapi if FRED_API_KEY is configured, with an automated public fallback.
Outputs typed, standardized Polars Parquet tables.
"""

from datetime import datetime
from pathlib import Path
import sys
import polars as pl
import requests

# Add repository root to path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import FRED_API_KEY, FRED_DATA_PARQUET, FRED_SERIES


def fetch_fred_public_csv(series_id: str) -> pl.DataFrame:
    """Fallback fetch directly from FRED's public download endpoint (no API key needed)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    response = requests.get(url, timeout=15)
    response.raise_for_status()

    # Read into Polars from CSV bytes
    df = pl.read_csv(response.content, null_values=["."])
    # The columns are typically [DATE, <SERIES_ID>]
    date_col = df.columns[0]
    val_col = df.columns[1]

    return (
        df.filter(pl.col(val_col).is_not_null())
        .select(
            pl.col(date_col).cast(pl.Date).alias("date"),
            pl.col(val_col).cast(pl.Float64).alias("value"),
        )
    )


def fetch_fred_series(series_map: dict[str, str], start_date: str = "2015-01-01") -> pl.DataFrame:
    """
    Downloads historical macro series from FRED.
    Attempts fredapi if FRED_API_KEY is present; falls back to public endpoint otherwise.
    """
    use_api = bool(FRED_API_KEY and FRED_API_KEY != "your_fred_api_key_here")
    fred_client = None

    if use_api:
        from fredapi import Fred
        print("[*] Using authenticated FRED API client.")
        fred_client = Fred(api_key=FRED_API_KEY)
    else:
        print("[*] No FRED_API_KEY detected. Using public FRED direct endpoint.")

    frames: list[pl.DataFrame] = []

    for label, series_id in series_map.items():
        print(f"[*] Ingesting macro series: {label} ({series_id})...")
        try:
            if fred_client:
                s = fred_client.get_series(series_id, observation_start=start_date)
                s_df = pl.DataFrame({
                    "date": [d.strftime("%Y-%m-%d") for d in s.index],
                    "value": [float(v) if v == v else None for v in s.values],
                }).with_columns(pl.col("date").str.to_date("%Y-%m-%d")).cast({"value": pl.Float64})
            else:
                s_df = fetch_fred_public_csv(series_id).filter(pl.col("date") >= pl.lit(start_date).str.to_date("%Y-%m-%d"))

            s_df = s_df.with_columns(
                pl.lit(label).alias("series_name"),
                pl.lit(series_id).alias("series_id"),
            ).select(["date", "series_name", "series_id", "value"])

            frames.append(s_df)
        except Exception as e:
            print(f"[!] Error fetching {series_id}: {e}")

    if not frames:
        raise RuntimeError("No macroeconomic data could be retrieved from FRED.")

    combined = pl.concat(frames).sort(["date", "series_id"])
    return combined


def run_macro_ingestion() -> Path:
    """Entry point for macro series ingestion."""
    df = fetch_fred_series(FRED_SERIES, start_date="2015-01-01")
    FRED_DATA_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(FRED_DATA_PARQUET, compression="zstd")
    print(f"[+] Successfully wrote {df.height} rows to {FRED_DATA_PARQUET}")
    return FRED_DATA_PARQUET


if __name__ == "__main__":
    run_macro_ingestion()