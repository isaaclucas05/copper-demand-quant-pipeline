"""
Verification harness for target generation and purged walk-forward cross-validation.
"""

from pathlib import Path
import sys
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from config.settings import FEATURES_PARQUET
from src.models.splitters import PurgedWalkForwardCV, construct_targets


def verify_targets_and_cv():
    df = pl.read_parquet(FEATURES_PARQUET)
    labeled = construct_targets(df)
    
    # Filter observations where 20-day target is known (non-null forward window)
    # The last 20 rows will have null forward returns due to shift(-20)
    labeled_valid = labeled.filter(pl.col("forward_ret_20d").is_not_null())
    total_valid = labeled_valid.height

    print(f"[*] Total valid labeled rows: {total_valid}")
    print(f"[*] Target 5D distribution:\n{labeled_valid['target_5d'].value_counts()}")
    print(f"[*] Target 20D distribution:\n{labeled_valid['target_20d'].value_counts()}")

    # Test PurgedWalkForwardCV on a 20-day horizon with 5 folds
    cv = PurgedWalkForwardCV(n_splits=5, horizon=20, min_train_size=1000)
    print("\n[*] Evaluating Walk-Forward Folds:")
    
    dates = labeled_valid["date"].to_list()
    
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(total_valid)):
        train_start_date = dates[int(train_idx[0])]
        train_end_date = dates[int(train_idx[-1])]
        test_start_date = dates[int(test_idx[0])]
        test_end_date = dates[int(test_idx[-1])]
        gap = int(test_idx[0] - train_idx[-1])
        
        print(
            f"  Fold {fold_idx + 1}: "
            f"Train [{train_start_date} to {train_end_date}] (n={len(train_idx)}) | "
            f"Test [{test_start_date} to {test_end_date}] (n={len(test_idx)}) | "
            f"Purge Gap: {gap} bars"
        )
        assert gap >= 20, f"Purge gap violation detected! Gap was only {gap} bars."

    print("\n[+] Verification successful: Purge gaps strictly respected across all folds.")


if __name__ == "__main__":
    verify_targets_and_cv()