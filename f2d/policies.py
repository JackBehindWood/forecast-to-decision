"""Order-up-to levels from point forecasts and past forecast errors.

Notation. A decision is taken at the end of week t. An order placed then with lead time
L arrives for week t + 1 + L, so the order-up-to level has to cover demand over the
protection interval of L + 1 weeks: weeks t + 1 .. t + L + 1.

`F[s, c, k]` is the forecast for week c + 1 + k made with data through week c.
`cum_errors` turns this into protection-interval errors E_L[s, c] = actual - forecast
(summed over the L + 1 weeks) for every cutoff c. At decision time t only cutoffs with
c + L + 1 <= t are fully observed, so each policy uses the last `window` of those.
"""

from __future__ import annotations

from math import ceil

import numpy as np
from scipy.stats import norm

METHODS = ("point", "normal", "empirical", "empirical_lt", "pooled", "pooled_lt")


def cum_forecast(F: np.ndarray, L: int) -> np.ndarray:
    """Forecast of demand over the protection interval, [series, cutoffs]."""
    return F[:, :, : L + 1].sum(axis=2)


def cum_errors(Y: np.ndarray, F: np.ndarray, L: int) -> np.ndarray:
    """Protection-interval errors E_L[s, c] = actual - forecast, NaN where not defined."""
    n_series, n_weeks = Y.shape
    ycum = np.concatenate([np.zeros((n_series, 1)), np.cumsum(Y, axis=1)], axis=1)  # ycum[:, w] = sum Y[:w]
    actual = np.full((n_series, n_weeks), np.nan)
    c = np.arange(n_weeks - L - 1)
    actual[:, c] = ycum[:, c + L + 2] - ycum[:, c + 1]  # weeks c+1 .. c+L+1
    return actual - cum_forecast(F, L)


def actual_cover(Y: np.ndarray, t: int, L: int) -> np.ndarray:
    """Actual demand over weeks t+1 .. t+L+1 (used for oracle and coverage checks)."""
    return Y[:, t + 1 : t + L + 2].sum(axis=1)


def window(E: np.ndarray, t: int, L: int, K: int) -> np.ndarray:
    """The last K errors observable at decision time t, [series, K]."""
    hi = t - (L + 1)
    lo = hi - K + 1
    if lo < 0:
        raise ValueError("not enough history for the error window")
    w = E[:, lo : hi + 1]
    if np.isnan(w).any():
        raise ValueError("error window contains missing values: forecasts start too late")
    return w


def conformal_quantile(samples: np.ndarray, q: float) -> np.ndarray:
    """Row-wise empirical quantile with the finite-sample (n + 1) correction."""
    n = samples.shape[1]
    level = min(1.0, ceil((n + 1) * q) / n)
    return np.quantile(samples, level, axis=1, method="higher")


def demand_scale(Y: np.ndarray, t: int, K: int) -> np.ndarray:
    """Mean weekly demand over the last K weeks up to t (known at decision time), at least 1."""
    return np.maximum(Y[:, max(0, t - K + 1) : t + 1].mean(axis=1), 1.0)


def pooled_errors(E: np.ndarray, Y: np.ndarray, t: int, L: int, K: int) -> np.ndarray:
    """Past errors of all series divided by each series' demand scale, pooled into one sample."""
    return (window(E, t, L, K) / demand_scale(Y, t, K)[:, None]).ravel()


def order_up_to(
    method: str,
    Y: np.ndarray,
    F: np.ndarray,
    E: dict[int, np.ndarray],
    t: int,
    q: float,
    L_plan: int = 2,
    lead_times: tuple[int, ...] = (1, 2, 3),
    lead_probs: tuple[float, ...] = (0.25, 0.5, 0.25),
    K: int = 52,
) -> np.ndarray:
    """Order-up-to level for every series at the end of week t, rounded up to whole units.

    point         forecast of the protection interval, no safety stock
    normal        forecast + z_q * RMSE of past errors (the textbook safety stock)
    empirical     forecast + empirical q-quantile of the same past errors
    empirical_lt  empirical quantile of forecast + errors mixed over the lead-time
                  distribution, so lead-time risk is priced in
    pooled        forecast + scale * one quantile of the scale-normalised errors of all series
                  (more samples for the tail than a single series' 52 weeks)
    pooled_lt     pooled quantile function mixed over the lead-time distribution
    oracle        the actual demand over the protection interval (a bound, not a policy)
    """
    base = cum_forecast(F, L_plan)[:, t]
    if method == "point":
        s = base
    elif method == "normal":
        w = window(E[L_plan], t, L_plan, K)
        s = base + norm.ppf(q) * np.sqrt((w**2).mean(axis=1))
    elif method == "empirical":
        s = base + conformal_quantile(window(E[L_plan], t, L_plan, K), q)
    elif method == "empirical_lt":
        parts = []
        for L, p in zip(lead_times, lead_probs, strict=True):
            reps = round(p / min(lead_probs))
            sample = cum_forecast(F, L)[:, [t]] + window(E[L], t, L, K)
            parts.extend([sample] * reps)
        s = conformal_quantile(np.concatenate(parts, axis=1), q)
    elif method == "pooled":
        e = pooled_errors(E[L_plan], Y, t, L_plan, K)
        s = base + demand_scale(Y, t, K) * np.quantile(e, q, method="higher")
    elif method == "pooled_lt":
        scale = demand_scale(Y, t, K)[:, None]
        grid = np.linspace(0.0, 1.0, 1001)
        parts = []
        for L, p in zip(lead_times, lead_probs, strict=True):
            reps = round(p / min(lead_probs))
            g = np.quantile(pooled_errors(E[L], Y, t, L, K), grid, method="higher")
            parts.extend([cum_forecast(F, L)[:, [t]] + scale * g[None, :]] * reps)
        s = np.quantile(np.concatenate(parts, axis=1), q, axis=1, method="higher")
    elif method == "oracle":
        s = actual_cover(Y, t, L_plan)
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.ceil(np.maximum(s, 0.0))
