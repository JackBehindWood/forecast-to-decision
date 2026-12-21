"""Weekly periodic-review inventory simulator, vectorised over series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimResult:
    holding_cost: np.ndarray  # per series, over the scored weeks
    shortage_cost: np.ndarray
    demand: np.ndarray  # units demanded in the scored weeks
    served: np.ndarray  # units served straight from stock
    avg_inventory: np.ndarray  # mean end-of-week units on hand

    @property
    def cost(self) -> np.ndarray:
        return self.holding_cost + self.shortage_cost


def simulate(
    Y: np.ndarray,
    S: np.ndarray,
    first_week: int,
    lead_times: np.ndarray,
    holding: float = 1.0,
    shortage: float = 9.0,
    backorders: bool = False,
    warmup: int = 4,
) -> SimResult:
    """Run an order-up-to policy over weeks first_week .. last week of Y.

    Y            demand [series, weeks]
    S            order-up-to levels [series, simulated weeks]; S[:, i] is decided at the end
                 of week first_week - 1 + i, so S[:, 0] sets the initial stock and the
                 last decision is the one at the end of the second to last week
    lead_times   [weeks_simulated, series] integer lead time of the order placed at the end
                 of simulated week i; the order arrives at the start of week
                 first_week + i + 1 + L
    holding      cost per unit on hand at the end of a week
    shortage     cost per unit of lost demand (lost sales), or per unit-week of backlog
    warmup       weeks at the start excluded from the scored totals

    Initial stock is the first order-up-to level with an empty pipeline.
    """
    n_series, n_weeks = Y.shape
    n_steps = n_weeks - first_week
    if S.shape != (n_series, n_steps) or lead_times.shape != (n_steps, n_series):
        raise ValueError("S needs one column and lead_times one row per simulated week")
    horizon = int(lead_times.max()) + 2
    arrivals = np.zeros((n_series, n_steps + horizon))
    on_hand = S[:, 0].copy()
    backlog = np.zeros(n_series)
    hold = np.zeros(n_series)
    short = np.zeros(n_series)
    dem = np.zeros(n_series)
    served = np.zeros(n_series)
    inv = np.zeros(n_series)
    rows = np.arange(n_series)
    for i in range(n_steps):
        on_hand = on_hand + arrivals[:, i]
        d = Y[:, first_week + i].astype(float)
        if backorders:
            cleared = np.minimum(on_hand, backlog)
            on_hand = on_hand - cleared
            backlog = backlog - cleared
        sold = np.minimum(on_hand, d)
        on_hand = on_hand - sold
        unmet = d - sold
        if backorders:
            backlog = backlog + unmet
            short_i = shortage * backlog
        else:
            short_i = shortage * unmet
        if i >= warmup:
            hold += holding * on_hand
            short += short_i
            dem += d
            served += sold
            inv += on_hand
        position = on_hand - backlog + arrivals[:, i + 1 :].sum(axis=1)
        if i + 1 < n_steps:
            order = np.maximum(S[:, i + 1] - position, 0.0)
            arrivals[rows, i + 1 + lead_times[i]] += order
    scored = n_steps - warmup
    return SimResult(hold, short, dem, served, inv / scored)
