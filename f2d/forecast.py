"""Rolling-origin forecasts with StatsForecast.

`cross_validation` refits every model at each cutoff using only data up to that
cutoff, so the forecast array holds no look-ahead: F[s, c, k] is the forecast for
week c + 1 + k made with data through week c.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, SimpleExponentialSmoothingOptimized, WindowAverage

from .data import week_dates

HORIZON = 4  # protection interval is at most lead time 3 + review period 1

MODELS = {
    "SES": lambda: SimpleExponentialSmoothingOptimized(alias="SES"),
    "WindowAvg8": lambda: WindowAverage(window_size=8, alias="WindowAvg8"),
    "SeasonalNaive52": lambda: SeasonalNaive(season_length=52, alias="SeasonalNaive52"),
}


def forecast_array(
    weekly: np.ndarray, first_cutoff: int, models: list[str] | None = None
) -> dict[str, np.ndarray]:
    """Rolling-origin point forecasts for every cutoff from `first_cutoff` to the last
    cutoff that still has HORIZON observed weeks after it (n_weeks - HORIZON - 1).

    Returns {model: F} with F of shape [series, weeks, HORIZON]; NaN where no forecast
    was made.
    """
    n_series, n_weeks = weekly.shape
    last_cutoff = n_weeks - HORIZON - 1
    if not 0 < first_cutoff <= last_cutoff:
        raise ValueError("first_cutoff must lie in (0, n_weeks - HORIZON - 1]")
    names = models or list(MODELS)
    dates = week_dates(n_weeks)
    ids = np.repeat(np.arange(n_series), n_weeks)
    df = pd.DataFrame({"unique_id": ids, "ds": np.tile(dates, n_series), "y": weekly.ravel().astype(float)})
    sf = StatsForecast(models=[MODELS[m]() for m in names], freq="7D", n_jobs=-1)
    n_windows = last_cutoff - first_cutoff + 1
    # cutoff c is the last training week; the first window's cutoff is n_weeks - HORIZON - (n_windows - 1)
    cv = sf.cross_validation(df=df, h=HORIZON, n_windows=n_windows, step_size=1)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    cut_idx = cv["cutoff"].map(date_to_idx).to_numpy()
    ds_idx = cv["ds"].map(date_to_idx).to_numpy()
    k = ds_idx - cut_idx - 1
    s_idx = cv["unique_id"].to_numpy().astype(int)
    out: dict[str, np.ndarray] = {}
    for m in names:
        f = np.full((n_series, n_weeks, HORIZON), np.nan)
        f[s_idx, cut_idx, k] = cv[m].to_numpy()
        out[m] = f
    return out
