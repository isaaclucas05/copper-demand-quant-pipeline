"""
Ingestion module for historical market data via yfinance.
Fetches OHLCV series, standardizes schema, and saves to Parquet format via Polars.
"""

from datetime import datetime
from pathlib import Path
import sys
import polars as pl
import yfinance as yf

# Add repository root to path for direct script execution
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import MARKET_DATA_PARQUET, MARKET_TICKERS


def fetch_market_series(
    tickers: dict[str, str],
    start_date: str = "2015-01-01",
    end_date: str | None = None,
) -> pl.DataFrame:
    """
    Downloads daily historical OHLCV data for specified tickers and
    returns a tidy Polars DataFrame.
    """
    if end_date is None:
        end_date = datetime.today().strftime("%Y-%m-%d")

    ticker_symbols = list(tickers.values())
    print(f"[*] Downloading market data for {len(ticker_symbols)} symbols: {ticker_symbols}")

    # yfinance multi-ticker download
    raw_df = yf.download(
        tickers=ticker_symbols,
        start=start_date,
        end=end_date,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=True,
    )

    records: list[dict] = []

    # Map raw multi-index into normalized tabular rows
    for label, symbol in tickers.items():
        if symbol not in raw_df.columns.levels[0]:
            print(f"[!] Warning: No data returned for symbol {symbol} ({label})")
            continue

        sym_df = raw_df[symbol].dropna(how="all").reset_index()

        for row in sym_df.itertuples():
            records.append(
                {
                    "date": row.Date.strftime("%Y-%m-%d") if hasattr(row.Date, "strftime") else str(row.Date)[:10],
                    "asset_id": label,
                    "ticker": symbol,
                    "open": float(row.Open) if hasattr(row, "Open") and row.Open == row.Open else None,
                    "high": float(row.High) if hasattr(row, "High") and row.High == row.High else None,
                    "low": float(row.Low) if hasattr(row, "Low") and row.Low == row.Low else None,
                    "close": float(row.Close) if hasattr(row, "Close") and row.Close == row.Close else None,
                    "volume": float(row.Volume) if hasattr(row, "Volume") and row.Volume == row.Volume else None,
                }
            )

    # Cast to strongly-typed Polars DataFrame
    schema = {
        "date": pl.Date,
        "asset_id": pl.String,
        "ticker": pl.String,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
    }

    df = pl.DataFrame(records).with_columns(pl.col("date").str.to_date("%Y-%m-%d")).cast(schema)
    return df.sort(["date", "ticker"])


def run_market_ingestion() -> Path:
    """
    Entry point to fetch and persist market data to Parquet.
    """
    df = fetch_market_series(tickers=MARKET_TICKERS, start_date="2015-01-01")
    MARKET_DATA_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(MARKET_DATA_PARQUET, compression="zstd")
    print(f"[+] Successfully wrote {df.height} rows to {MARKET_DATA_PARQUET}")
    return MARKET_DATA_PARQUET


if __name__ == "__main__":
    run_market_ingestion()