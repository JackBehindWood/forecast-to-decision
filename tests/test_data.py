import numpy as np

from f2d.data import select_series, weekly_demand


def test_weekly_demand_sums_blocks_and_drops_partial_week():
    daily = np.arange(1, 16)[None, :]  # 15 days -> 2 full weeks
    w = weekly_demand(daily)
    assert w.shape == (1, 2)
    assert w[0, 0] == sum(range(1, 8)) and w[0, 1] == sum(range(8, 15))


def test_select_series_is_seeded_and_filters_thin_series():
    rng = np.random.default_rng(0)
    weekly = rng.poisson(10, size=(100, 250))
    weekly[:20] = 0  # not on sale
    a = select_series(weekly, 30, seed=1)
    assert np.array_equal(a, select_series(weekly, 30, seed=1))
    assert (a >= 20).all() and len(set(a)) == 30
