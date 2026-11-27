"""
LightGBM training engine for COMEX Copper directional forecasting.
Evaluates out-of-fold generalization across Purged Walk-Forward folds
and persists production model artifacts.
"""

from pathlib import Path
import pickle
import sys
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import FEATURES_PARQUET, MODELS_DIR
from src.models.splitters import PurgedWalkForwardCV, construct_targets

# Regularized hyperparameters to prevent single-tree overfitting on macro time-series
LGB_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.015,
    "num_leaves": 7,
    "max_depth": 3,
    "feature_fraction": 0.65,
    "bagging_fraction": 0.75,
    "bagging_freq": 1,
    "min_child_samples": 50,
    "lambda_l1": 1.0,
    "lambda_l2": 5.0,
    "verbose": -1,
    "random_state": 42,
}


def prepare_feature_matrix(df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """
    Separates stationary predictive features from targets, metadata, sparse LME columns,
    and non-stationary raw price/balance-sheet levels.
    """
    exclude_cols = {
        "date",
        "forward_ret_5d",
        "forward_ret_20d",
        "target_5d",
        "target_20d",
        # Sparse recent-only LME columns
        "cash_settlement_usd",
        "three_month_usd",
        "lme_stock_mt",
        "lme_cash_3m_spread",
        "lme_stock_chg_20d",
        "lme_spread_z60",
        # Non-stationary raw price & level columns (prevent regime boundary overfitting)
        "copper_close",
        "copper_volume",
        "gold_close",
        "crude_oil_close",
        "us_dollar_index_close",
        "copper_miners_etf_close",
        "fcx_close",
        "scco_close",
        "copper_sma_50",
        "copper_sma_200",
        "fed_total_assets",
        "us_m2_money_supply",
        "us_cpi",
        "us_industrial_production",
        "open_interest",
        "managed_money_long",
        "managed_money_short",
        "managed_money_net",
        "commercial_long",
        "commercial_short",
        "commercial_net",
    }
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    return df, sorted(feature_cols)


def evaluate_horizon(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    horizon: int,
    n_splits: int = 5,
) -> dict:
    """
    Runs purged walk-forward cross-validation for a specific target horizon.
    """
    # Filter rows where target is defined
    valid_df = df.filter(pl.col(target_col).is_not_null())
    X = valid_df.select(feature_cols).to_numpy()
    y = valid_df[target_col].to_numpy()

    cv = PurgedWalkForwardCV(n_splits=n_splits, horizon=horizon, min_train_size=1000)

    oof_preds = np.zeros(len(y))
    oof_mask = np.zeros(len(y), dtype=bool)
    feature_importances = np.zeros(len(feature_cols))

    print(f"\n=======================================================")
    print(f"[*] Training Walk-Forward LightGBM for Target: {target_col.upper()} (H={horizon})")
    print(f"=======================================================")

    fold_accuracies = []
    fold_aucs = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(len(y))):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
        valid_data = lgb.Dataset(X_test, label=y_test, feature_name=feature_cols, reference=train_data)

        booster = lgb.train(
            LGB_PARAMS,
            train_data,
            num_boost_round=300,
            valid_sets=[train_data, valid_data],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )

        test_pred_prob = booster.predict(X_test, num_iteration=booster.best_iteration)
        oof_preds[test_idx] = test_pred_prob
        oof_mask[test_idx] = True

        acc = accuracy_score(y_test, (test_pred_prob >= 0.5).astype(int))
        auc = roc_auc_score(y_test, test_pred_prob)
        fold_accuracies.append(acc)
        fold_aucs.append(auc)

        feature_importances += booster.feature_importance(importance_type="gain")

        print(f"  Fold {fold_idx + 1} | Best Round: {booster.best_iteration:3d} | Acc: {acc:.3f} | ROC AUC: {auc:.3f}")

    # Aggregate Out-of-Fold (OOF) Metrics
    oof_y = y[oof_mask]
    oof_p = oof_preds[oof_mask]
    total_acc = accuracy_score(oof_y, (oof_p >= 0.5).astype(int))
    total_auc = roc_auc_score(oof_y, oof_p)
    total_brier = brier_score_loss(oof_y, oof_p)

    print(f"\n--- OOF Summary ({target_col}) ---")
    print(f"  Mean Accuracy:   {total_acc:.4f}")
    print(f"  Mean ROC AUC:    {total_auc:.4f}")
    print(f"  Brier Score:     {total_brier:.4f}")

    # Train Final Full-History Production Model
    full_train = lgb.Dataset(X, label=y, feature_name=feature_cols)
    final_booster = lgb.train(
        LGB_PARAMS,
        full_train,
        num_boost_round=120,
    )

    # Top Features
    top_indices = np.argsort(feature_importances)[::-1][:6]
    print(f"  Top Predictive Features (by Information Gain):")
    for rank, idx in enumerate(top_indices, 1):
        print(f"    {rank}. {feature_cols[idx]}")

    return {
        "booster": final_booster,
        "feature_cols": feature_cols,
        "accuracy": total_acc,
        "auc": total_auc,
        "brier": total_brier,
    }


def run_training_pipeline():
    """Trains both 5-day and 20-day directional copper models and exports artifacts."""
    raw_df = pl.read_parquet(FEATURES_PARQUET)
    df = construct_targets(raw_df)

    _, feature_cols = prepare_feature_matrix(df)
    print(f"[*] Total Features Identified: {len(feature_cols)}")

    # 1. Train 5-Day Horizon Model
    res_5d = evaluate_horizon(df, feature_cols, "target_5d", horizon=5)
    model_5d_path = MODELS_DIR / "lgb_copper_5d.pkl"
    with open(model_5d_path, "wb") as f:
        pickle.dump({"booster": res_5d["booster"], "features": feature_cols}, f)
    print(f"[+] Saved 5D model artifact to {model_5d_path}")

    # 2. Train 20-Day Horizon Model
    res_20d = evaluate_horizon(df, feature_cols, "target_20d", horizon=20)
    model_20d_path = MODELS_DIR / "lgb_copper_20d.pkl"
    with open(model_20d_path, "wb") as f:
        pickle.dump({"booster": res_20d["booster"], "features": feature_cols}, f)
    print(f"[+] Saved 20D model artifact to {model_20d_path}")


if __name__ == "__main__":
    run_training_pipeline()