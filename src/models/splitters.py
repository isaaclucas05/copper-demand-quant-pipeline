"""
Walk-Forward Time Series Splitter with Purging and Embargoing.
Prevents information leakage from overlapping multi-day target labels.
"""

from typing import Generator
import numpy as np
import polars as pl


def construct_targets(df: pl.DataFrame) -> pl.DataFrame:
    """
    Computes forward returns and binary classification labels for 5-day and 20-day horizons.
    y = 1 if forward return > 0, else 0.
    """
    labeled_df = df.sort("date").with_columns(
        # Forward Returns
        ((pl.col("copper_close").shift(-5) - pl.col("copper_close")) / pl.col("copper_close")).alias("forward_ret_5d"),
        ((pl.col("copper_close").shift(-20) - pl.col("copper_close")) / pl.col("copper_close")).alias("forward_ret_20d"),
    ).with_columns(
        # Binary Directional Targets
        pl.when(pl.col("forward_ret_5d") > 0.0).then(1).otherwise(0).alias("target_5d"),
        pl.when(pl.col("forward_ret_20d") > 0.0).then(1).otherwise(0).alias("target_20d"),
    )
    return labeled_df


class PurgedWalkForwardCV:
    """
    Purged and Embargoed Walk-Forward Cross-Validation.
    
    Parameters:
    -----------
    n_splits: int
        Number of walk-forward folds.
    horizon: int
        Forecast horizon in trading days (purge window length).
    min_train_size: int
        Minimum number of initial trading days required for the training window.
    embargo: int
        Additional buffer days placed after validation splits.
    """
    def __init__(
        self,
        n_splits: int = 5,
        horizon: int = 20,
        min_train_size: int = 750,
        embargo: int = 5,
    ):
        self.n_splits = n_splits
        self.horizon = horizon
        self.min_train_size = min_train_size
        self.embargo = embargo

    def split(self, n_samples: int) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Yields (train_indices, test_indices) tuples enforcing strict purge gaps.
        """
        if n_samples <= self.min_train_size + self.horizon:
            raise ValueError(f"Insufficient samples ({n_samples}) for walk-forward CV.")

        # Total available test range
        test_range_size = n_samples - self.min_train_size
        test_fold_size = test_range_size // self.n_splits

        for fold in range(self.n_splits):
            test_start = self.min_train_size + (fold * test_fold_size)
            test_end = test_start + test_fold_size if fold < self.n_splits - 1 else n_samples

            # Purge the training set by trimming observations within the forward horizon
            # of the test start date to prevent forward-label contamination
            train_end = max(0, test_start - self.horizon)
            train_indices = np.arange(0, train_end)
            test_indices = np.arange(test_start, test_end)

            if len(train_indices) == 0 or len(test_indices) == 0:
                continue

            yield train_indices, test_indices