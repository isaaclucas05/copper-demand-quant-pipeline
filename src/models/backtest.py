"""
Out-of-sample Walk-Forward Backtesting Engine for COMEX Copper.
Simulates historical trading decisions using strictly unseen walk-forward folds,
applying stationary ML probabilities, 50-day trend regime filtering, and spread friction.
"""

from pathlib import Path
import sys
import lightgbm as lgb
import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import FEATURES_PARQUET
from src.models.splitters import PurgedWalkForwardCV, construct_targets
from src.models.train import LGB_PARAMS, prepare_feature_matrix


def run_historical_backtest(
    initial_capital: float = 1000.0,
    risk_pct: float = 1.5,
    spread_cost: float = 0.0040,
    holding_horizon: int = 5,
    conviction_threshold: float = 0.56,
    use_trend_filter: bool = True,
) -> dict:
    """
    Runs a strict out-of-sample purged walk-forward simulation across historical data.
    """
    raw_df = pl.read_parquet(FEATURES_PARQUET)
    df = construct_targets(raw_df).filter(pl.col("forward_ret_20d").is_not_null())
    _, feature_cols = prepare_feature_matrix(df)

    X = df.select(feature_cols).to_numpy()
    y_5d = df["target_5d"].to_numpy()
    y_20d = df["target_20d"].to_numpy()
    dates = df["date"].to_list()
    closes = df["copper_close"].to_numpy()
    fwd_ret = df[f"forward_ret_{holding_horizon}d"].to_numpy()
    vols = df["copper_vol_20d"].to_numpy()
    dist_sma50 = df["dist_sma_50"].to_numpy()
    rsi_14 = df["copper_rsi_14"].to_numpy()

    n_samples = len(df)
    oos_prob_5d = np.full(n_samples, np.nan)
    oos_prob_20d = np.full(n_samples, np.nan)

    # Generate strictly out-of-sample predictions for 5D and 20D models
    cv_5d = PurgedWalkForwardCV(n_splits=5, horizon=5, min_train_size=1000)
    for train_idx, test_idx in cv_5d.split(n_samples):
        dtrain = lgb.Dataset(X[train_idx], label=y_5d[train_idx])
        model = lgb.train(LGB_PARAMS, dtrain, num_boost_round=120)
        oos_prob_5d[test_idx] = model.predict(X[test_idx])

    cv_20d = PurgedWalkForwardCV(n_splits=5, horizon=20, min_train_size=1000)
    for train_idx, test_idx in cv_20d.split(n_samples):
        dtrain = lgb.Dataset(X[train_idx], label=y_20d[train_idx])
        model = lgb.train(LGB_PARAMS, dtrain, num_boost_round=120)
        oos_prob_20d[test_idx] = model.predict(X[test_idx])

    valid_start = int(np.where(~np.isnan(oos_prob_5d) & ~np.isnan(oos_prob_20d))[0][0])

    equity = initial_capital
    equity_curve = []
    trade_logs = []

    directional_correct = 0
    directional_total = 0
    lower_threshold = 1.0 - conviction_threshold

    idx = valid_start
    while idx < n_samples - holding_horizon:
        p5 = oos_prob_5d[idx]
        p20 = oos_prob_20d[idx]
        blended = (0.5 * p5) + (0.5 * p20)

        spot = closes[idx]
        atr = vols[idx] * spot * np.sqrt(20) if not np.isnan(vols[idx]) else 0.08
        actual_ret = fwd_ret[idx]
        actual_dir = "UP" if actual_ret > 0 else "DOWN"
        trend_50 = dist_sma50[idx] if not np.isnan(dist_sma50[idx]) else 0.0
        rsi = rsi_14[idx] if not np.isnan(rsi_14[idx]) else 50.0

        raw_stance = "NEUTRAL"
        if blended >= conviction_threshold:
            raw_stance = "LONG"
        elif blended <= lower_threshold:
            raw_stance = "SHORT"

        # Apply 50-Day Trend Regime Filter (allow counter-trend only at extreme RSI exhaustion)
        if use_trend_filter and raw_stance != "NEUTRAL":
            if raw_stance == "LONG" and trend_50 < 0 and rsi > 30:
                raw_stance = "NEUTRAL"
            elif raw_stance == "SHORT" and trend_50 > 0 and rsi < 70:
                raw_stance = "NEUTRAL"

        stance = raw_stance

        if stance in ("LONG", "SHORT"):
            directional_total += 1
            is_correct = (stance == "LONG" and actual_dir == "UP") or (stance == "SHORT" and actual_dir == "DOWN")
            if is_correct:
                directional_correct += 1

            risk_distance = 1.2 * atr
            max_cash_risk = equity * (risk_pct / 100.0)
            units = max_cash_risk / ((risk_distance + spread_cost) * 1.30)

            # Check path across holding horizon for Stop Loss or Take Profit hit
            future_window = closes[idx + 1 : idx + holding_horizon + 1]
            tp_target = 1.5 * atr
            sl_limit = 1.2 * atr
            realized_move = None

            for step_price in future_window:
                move = (step_price - spot) if stance == "LONG" else (spot - step_price)
                if move <= -sl_limit:
                    realized_move = -sl_limit
                    break
                if move >= tp_target:
                    realized_move = tp_target
                    break

            if realized_move is None:
                end_price = closes[idx + holding_horizon]
                realized_move = (end_price - spot) if stance == "LONG" else (spot - end_price)

            net_move_per_lb = realized_move - spread_cost
            trade_pnl = units * net_move_per_lb * 1.30
            trade_pnl = max(trade_pnl, -max_cash_risk)
            equity += trade_pnl

            trade_logs.append({
                "entry_date": dates[idx],
                "exit_date": dates[idx + holding_horizon],
                "stance": stance,
                "blended_prob": round(blended * 100.0, 1),
                "entry_price": round(spot, 4),
                "exit_price": round(closes[idx + holding_horizon], 4),
                "actual_move": actual_dir,
                "correct": "✅" if is_correct else "❌",
                "pnl_gbp": round(trade_pnl, 2),
                "equity_gbp": round(equity, 2),
            })

            equity_curve.append({"date": dates[idx + holding_horizon], "equity": round(equity, 2)})
            idx += holding_horizon
        else:
            equity_curve.append({"date": dates[idx], "equity": round(equity, 2)})
            idx += 1

    accuracy_pct = round((directional_correct / directional_total) * 100.0, 2) if directional_total > 0 else 0.0
    wins = sum(1 for t in trade_logs if t["pnl_gbp"] > 0)
    win_rate_pct = round((wins / len(trade_logs)) * 100.0, 2) if trade_logs else 0.0
    net_return_pct = round(((equity - initial_capital) / initial_capital) * 100.0, 2)

    return {
        "accuracy_pct": accuracy_pct,
        "win_rate_pct": win_rate_pct,
        "total_trades": directional_total,
        "correct_calls": directional_correct,
        "initial_capital": initial_capital,
        "final_equity": round(equity, 2),
        "net_return_pct": net_return_pct,
        "equity_df": pl.DataFrame(equity_curve) if equity_curve else pl.DataFrame(),
        "trades_df": pl.DataFrame(trade_logs) if trade_logs else pl.DataFrame(),
    }


if __name__ == "__main__":
    res = run_historical_backtest()
    print(f"Out-of-Sample Directional Accuracy: {res['accuracy_pct']}% ({res['correct_calls']}/{res['total_trades']} trades)")
    print(f"Trade Win Rate (Net of Spread):    {res['win_rate_pct']}%")
    print(f"Starting Capital: £{res['initial_capital']:.2f} -> Ending Equity: £{res['final_equity']:.2f} ({res['net_return_pct']:+.2f}%)")