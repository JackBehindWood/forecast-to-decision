"""Load a fixed, documented sample of weekly demand series from the M5 dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

M5_DIR = Path("data/m5/datasets")
N_WEEKS = 277  # 1941 days = 277 full weeks (d_1 is Saturday 2011-01-29); last 2 days dropped
FIRST_DATE = pd.Timestamp("2011-01-29")


def weekly_demand(daily: np.ndarray) -> np.ndarray:
    """Sum daily demand [series, days] into weekly demand [series, weeks]."""
    n_series, n_days = daily.shape
    n_weeks = n_days // 7
    return daily[:, : n_weeks * 7].reshape(n_series, n_weeks, 7).sum(axis=2)


def select_series(
    weekly: np.ndarray, n: int, seed: int, min_mean: float = 5.0, min_active: int = 200
) -> np.ndarray:
    """Pick `n` series at random from those with enough demand history.

    A series qualifies when its mean weekly demand is at least `min_mean` units and
    at least `min_active` weeks have positive demand. This drops items that were not
    yet on sale for most of the history. The choice is seeded and reproducible.
    """
    mean = weekly.mean(axis=1)
    active = (weekly > 0).sum(axis=1)
    eligible = np.flatnonzero((mean >= min_mean) & (active >= min_active))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eligible, size=n, replace=False))


def ensure_m5() -> None:
    """Download M5 (about 50 MB zipped, public) to data/ if it is not there yet."""
    if not (M5_DIR / "sales_train_evaluation.csv").exists():
        from datasetsforecast.m5 import M5

        M5.download("data")


def load_m5(n_series: int = 400, seed: int = 0, root: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (meta, weekly demand [series, weeks]) for the selected series."""
    if root is None:
        ensure_m5()
    path = (root or M5_DIR) / "sales_train_evaluation.csv"
    raw = pd.read_csv(path)
    day_cols = [c for c in raw.columns if c.startswith("d_")]
    weekly = weekly_demand(raw[day_cols].to_numpy(dtype=np.int64))
    idx = select_series(weekly, n_series, seed)
    meta = raw.iloc[idx][["item_id", "dept_id", "cat_id", "store_id"]].reset_index(drop=True)
    meta["unique_id"] = meta["item_id"] + "_" + meta["store_id"]
    return meta, weekly[idx]


def week_dates(n_weeks: int) -> pd.DatetimeIndex:
    return pd.date_range(FIRST_DATE, periods=n_weeks, freq="7D")
