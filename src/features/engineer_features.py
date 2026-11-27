"""
Feature engineering pipeline for copper directional forecasting.
Constructs relative value, positioning squeeze, lead-lag, trend regime, and momentum features.
"""

from pathlib import Path
import sys
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import FEATURES_PARQUET, MASTER_HARMONIZED_PARQUET


def compute_rolling_zscore(expr: pl.Expr, window: int) -> pl.Expr:
    """Computes rolling z-score over a specified lookback window."""
    mean = expr.rolling_mean(window_size=window)
    std = expr.rolling_std(window_size=window)
    return (expr - mean) / (std + 1e-8)


def compute_rolling_percentile(expr: pl.Expr, window: int) -> pl.Expr:
    """Computes rolling rank percentile [0, 1] over a lookback window."""
    rank = expr.rolling_rank(window_size=window)
    return rank / window


def build_quantitative_features() -> pl.DataFrame:
    """Loads master table and applies feature engineering expressions."""
    df = pl.read_parquet(MASTER_HARMONIZED_PARQUET).sort("date")

    print(f"[*] Transforming {df.height} raw harmonized records into upgraded feature set...")

    # Pre-compute price changes for RSI-14
    df = df.with_columns(
        (pl.col("copper_close") - pl.col("copper_close").shift(1)).alias("price_diff")
    ).with_columns(
        pl.when(pl.col("price_diff") > 0).then(pl.col("price_diff")).otherwise(0.0).alias("gain"),
        pl.when(pl.col("price_diff") < 0).then(-pl.col("price_diff")).otherwise(0.0).alias("loss"),
    )

    engineered = df.with_columns(
        # 1. Trend Regime & Moving Average Distance (Crucial for regime filtering)
        pl.col("copper_close").rolling_mean(50).alias("copper_sma_50"),
        pl.col("copper_close").rolling_mean(200).alias("copper_sma_200"),
        ((pl.col("copper_close") - pl.col("copper_close").rolling_mean(50)) / pl.col("copper_close").rolling_mean(50)).alias("dist_sma_50"),
        ((pl.col("copper_close") - pl.col("copper_close").rolling_mean(200)) / pl.col("copper_close").rolling_mean(200)).alias("dist_sma_200"),

        # 2. RSI-14 Momentum Oscillator
        (100.0 - (100.0 / (1.0 + (pl.col("gain").rolling_mean(14) / (pl.col("loss").rolling_mean(14) + 1e-8))))).alias("copper_rsi_14"),

        # 3. Macro & Cross-Asset Ratios
        (pl.col("copper_close") / pl.col("gold_close")).alias("copper_gold_ratio"),
        (pl.col("copper_close") / pl.col("crude_oil_close")).alias("copper_oil_ratio"),
        (pl.col("copper_miners_etf_close") / pl.col("copper_close")).alias("miner_copper_ratio"),
        (pl.col("cash_settlement_usd") - pl.col("three_month_usd")).alias("lme_cash_3m_spread"),

        # 4. Log Returns (Commodity, Equities, Currencies, Rates)
        (pl.col("copper_close").log() - pl.col("copper_close").shift(5).log()).alias("copper_ret_5d"),
        (pl.col("copper_close").log() - pl.col("copper_close").shift(20).log()).alias("copper_ret_20d"),
        (pl.col("copper_close").log() - pl.col("copper_close").shift(60).log()).alias("copper_ret_60d"),
        (pl.col("us_dollar_index_close").log() - pl.col("us_dollar_index_close").shift(20).log()).alias("dxy_ret_20d"),
        (pl.col("gold_close").log() - pl.col("gold_close").shift(20).log()).alias("gold_ret_20d"),
        (pl.col("copper_miners_etf_close").log() - pl.col("copper_miners_etf_close").shift(20).log()).alias("miners_ret_20d"),

        # 5. Volatility & Inventory Momentum
        (pl.col("copper_close").log() - pl.col("copper_close").shift(1).log()).rolling_std(20).alias("copper_vol_20d"),
        ((pl.col("lme_stock_mt") - pl.col("lme_stock_mt").shift(20)) / (pl.col("lme_stock_mt").shift(20) + 1e-8)).alias("lme_stock_chg_20d"),

        # 6. Positioning & Open Interest Dynamics
        (pl.col("managed_money_net") / (pl.col("open_interest") + 1e-8)).alias("managed_money_net_pct_oi"),
        (pl.col("commercial_net") / (pl.col("open_interest") + 1e-8)).alias("commercial_net_pct_oi"),
        ((pl.col("open_interest") - pl.col("open_interest").shift(20)) / (pl.col("open_interest").shift(20) + 1e-8)).alias("oi_chg_20d"),

        # 7. Macro Liquidity Dynamics
        ((pl.col("us_m2_money_supply") - pl.col("us_m2_money_supply").shift(20)) / (pl.col("us_m2_money_supply").shift(20) + 1e-8)).alias("m2_growth_20d"),
        ((pl.col("fed_total_assets") - pl.col("fed_total_assets").shift(20)) / (pl.col("fed_total_assets").shift(20) + 1e-8)).alias("fed_assets_chg_20d"),
    ).drop(["price_diff", "gain", "loss"])

    # Secondary rolling transforms
    final_df = engineered.with_columns(
        compute_rolling_zscore(pl.col("miner_copper_ratio"), window=60).alias("miner_copper_ratio_z60"),
        compute_rolling_zscore(pl.col("copper_gold_ratio"), window=60).alias("copper_gold_ratio_z60"),
        compute_rolling_percentile(pl.col("managed_money_net_pct_oi"), window=252).alias("spec_positioning_pct_1y"),
        compute_rolling_zscore(pl.col("lme_cash_3m_spread"), window=60).alias("lme_spread_z60"),
    )

    # Trim initial warm-up window
    clean_df = final_df.filter(pl.col("spec_positioning_pct_1y").is_not_null())
    return clean_df


def run_feature_engineering() -> Path:
    """Entry point for feature engineering."""
    features_df = build_quantitative_features()
    FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    features_df.write_parquet(FEATURES_PARQUET, compression="zstd")
    print(f"[+] Successfully wrote {features_df.height} rows with {len(features_df.columns)} features to {FEATURES_PARQUET}")
    return FEATURES_PARQUET


if __name__ == "__main__":
    run_feature_engineering()