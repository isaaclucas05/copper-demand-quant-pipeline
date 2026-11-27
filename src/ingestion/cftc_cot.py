"""
Ingestion module for CFTC Commitments of Traders (COT) reports.
Queries the official CFTC Public Reporting Socrata API for COMEX Copper (Market Code 085692).
Dataset: Disaggregated Futures Only (Dataset ID: 72hh-3qpy)
"""

from pathlib import Path
import sys
import polars as pl
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import CFTC_COPPER_MARKET_CODE, CFTC_COT_PARQUET


def fetch_cftc_copper_cot() -> pl.DataFrame:
    """
    Retrieves historical Disaggregated COT data for COMEX Copper
    from publicreporting.cftc.gov via Socrata SODA API.
    """
    base_url = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json",
    }

    all_records: list[dict] = []
    limit = 2000
    offset = 0

    print(f"[*] Querying CFTC Disaggregated COT (Market Code: {CFTC_COPPER_MARKET_CODE})...")

    while True:
        params = {
            "$where": f"cftc_contract_market_code='{CFTC_COPPER_MARKET_CODE}'",
            "$order": "report_date_as_yyyy_mm_dd ASC",
            "$limit": limit,
            "$offset": offset,
        }

        try:
            resp = requests.get(base_url, params=params, headers=headers, timeout=25)
            resp.raise_for_status()
            batch = resp.json()
        except Exception as e:
            print(f"[!] Error querying CFTC public reporting API: {e}")
            break

        if not batch:
            break

        print(f"  -> Fetched {len(batch)} records (offset {offset})...")

        for row in batch:
            raw_date = row.get("report_date_as_yyyy_mm_dd", "")[:10]
            if not raw_date:
                continue

            try:
                oi = float(row.get("open_interest_all", 0.0))
                mm_long = float(row.get("m_money_positions_long_all", 0.0))
                mm_short = float(row.get("m_money_positions_short_all", 0.0))
                comm_long = float(row.get("prod_merc_positions_long_all", row.get("prod_merc_positions_long", 0.0)))
                comm_short = float(row.get("prod_merc_positions_short_all", row.get("prod_merc_positions_short", 0.0)))

                all_records.append({
                    "date": raw_date,
                    "open_interest": oi,
                    "managed_money_long": mm_long,
                    "managed_money_short": mm_short,
                    "managed_money_net": mm_long - mm_short,
                    "commercial_long": comm_long,
                    "commercial_short": comm_short,
                    "commercial_net": comm_long - comm_short,
                })
            except (ValueError, TypeError):
                continue

        if len(batch) < limit:
            break

        offset += limit

    if not all_records:
        raise RuntimeError("No records were retrieved from CFTC. Check internet connection and endpoint availability.")

    df = (
        pl.DataFrame(all_records)
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .sort("date")
        .unique(subset=["date"])
    )
    return df


def run_cot_ingestion() -> Path:
    """Entry point for CFTC positioning ingestion."""
    df = fetch_cftc_copper_cot()
    CFTC_COT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(CFTC_COT_PARQUET, compression="zstd")
    print(f"[+] Successfully saved {df.height} weekly records to {CFTC_COT_PARQUET}")
    return CFTC_COT_PARQUET


if __name__ == "__main__":
    run_cot_ingestion()