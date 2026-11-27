"""
Ingestion module for LME physical warehouse copper inventory.
Uses robust HTML table parsing to extract historical daily LME stocks and settlement values.
Persists clean, typed time-series into Parquet format.
"""

from datetime import datetime
import io
from pathlib import Path
import re
import sys
import pandas as pd
import polars as pl
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import LME_STOCKS_PARQUET

MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


def parse_date_string(val: str) -> str | None:
    """Parses date string format '06. November 2026' into '2026-11-06'."""
    clean = str(val).strip()
    m = re.search(r"(\d{1,2})\.\s*([A-Za-z]+)\s*(\d{4})", clean)
    if not m:
        return None
    d, month_str, yr = m.groups()
    m_num = MONTH_MAP.get(month_str.lower())
    if not m_num:
        return None
    return f"{int(yr):04d}-{m_num:02d}-{int(d):02d}"


def clean_numeric(series: pd.Series) -> pd.Series:
    """Strips commas and non-numeric formatting from scraped numbers."""
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace("US$", "", regex=False)
        .str.extract(r"(\d+\.?\d*)")[0]
        .astype(float)
    )


def fetch_lme_copper_stocks() -> pl.DataFrame:
    """
    Downloads historical LME stock tables.
    Iterates through recent annual archives if needed, parsing via pandas read_html.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    }

    url = "https://www.westmetall.com/en/markdaten.php?action=table&field=LME_Cu_cash"
    print(f"[*] Fetching LME Copper warehouse inventory from {url}...")

    resp = requests.get(url, headers=headers, timeout=25)
    resp.raise_for_status()

    # Use pandas read_html to parse any table layout safely
    tables = pd.read_html(io.StringIO(resp.text))
    if not tables:
        raise ValueError("No HTML tables found on the page.")

    # Locate the target data table containing dates and settlement prices
    target_table: pd.DataFrame | None = None
    for tbl in tables:
        col_names = " ".join([str(c) for c in tbl.columns]).lower()
        if any(k in col_names for k in ["date", "stock", "cash", "settlement"]):
            target_table = tbl
            break

    if target_table is None or target_table.empty:
        # Fallback to the first non-empty table with at least 4 columns
        for tbl in tables:
            if tbl.shape[1] >= 4 and tbl.shape[0] > 10:
                target_table = tbl
                break

    if target_table is None:
        raise RuntimeError("Could not find table containing LME stock series.")

    # Flatten multi-index columns if present
    if isinstance(target_table.columns, pd.MultiIndex):
        target_table.columns = ["_".join(map(str, c)).strip() for c in target_table.columns]

    # Assign standardized columns based on position
    cols = target_table.columns
    df_raw = target_table.copy()

    records: list[dict] = []
    for _, row in df_raw.iterrows():
        date_cand = parse_date_string(str(row.iloc[0]))
        if not date_cand:
            continue

        try:
            cash_val = float(str(row.iloc[1]).replace(",", "").replace(" ", "").strip())
        except (ValueError, TypeError):
            cash_val = None

        try:
            m3_val = float(str(row.iloc[2]).replace(",", "").replace(" ", "").strip())
        except (ValueError, TypeError):
            m3_val = None

        try:
            stock_val = float(str(row.iloc[3]).replace(",", "").replace(" ", "").strip())
        except (ValueError, TypeError):
            stock_val = None

        if stock_val is not None:
            records.append({
                "date": date_cand,
                "cash_settlement_usd": cash_val,
                "three_month_usd": m3_val,
                "lme_stock_mt": stock_val,
            })

    if not records:
        raise RuntimeError("Parsed table rows did not contain valid date/stock records.")

    print(f"[+] Successfully extracted {len(records)} daily records.")

    df = (
        pl.DataFrame(records)
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .sort("date")
        .unique(subset=["date"])
    )
    return df


def run_warehouse_ingestion() -> Path:
    """Entry point for warehouse stock ingestion."""
    df = fetch_lme_copper_stocks()
    LME_STOCKS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(LME_STOCKS_PARQUET, compression="zstd")
    print(f"[+] Successfully saved {df.height} daily warehouse records to {LME_STOCKS_PARQUET}")
    return LME_STOCKS_PARQUET


if __name__ == "__main__":
    run_warehouse_ingestion()