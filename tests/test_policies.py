import numpy as np
import pytest

from f2d.policies import conformal_quantile, cum_errors, order_up_to, window

H = 4


def synthetic(n_series=40, n_weeks=200, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.poisson(20, size=(n_series, n_weeks)).astype(float)
    F = np.full((n_series, n_weeks, H), 20.0)  # a constant (correct on average) forecast
    return Y, F


def errors(Y, F):
    return {L: cum_errors(Y, F, L) for L in (1, 2, 3)}


def test_cum_errors_matches_hand_computation():
    Y = np.arange(10, dtype=float)[None, :]
    F = np.zeros((1, 10, H))
    F[0, 3, :] = 1.0
    E = cum_errors(Y, F, L=1)  # protection interval = weeks 4 and 5 for cutoff 3
    assert E[0, 3] == (4 + 5) - 2.0
    assert np.isnan(E[0, 9])  # no observed future for the last cutoffs


def test_window_uses_only_fully_observed_errors():
    Y, F = synthetic()
    E = errors(Y, F)[2]
    t = 120
    w = window(E, t, 2, 52)
    assert w.shape == (Y.shape[0], 52)
    # the newest error in the window needs weeks up to (t - 3) + 3 = t
    assert np.array_equal(w[:, -1], E[:, t - 3])


@pytest.mark.parametrize("method", ["point", "normal", "empirical", "empirical_lt", "pooled", "pooled_lt"])
def test_no_look_ahead(method):
    """Changing demand after the decision week must not change the order-up-to level."""
    Y, F = synthetic()
    t = 150
    a = order_up_to(method, Y, F, errors(Y, F), t, 0.9)
    Y2 = Y.copy()
    Y2[:, t + 1 :] += 1000.0
    b = order_up_to(method, Y2, F, errors(Y2, F), t, 0.9)
    assert np.array_equal(a, b)


def test_empirical_quantile_is_calibrated_on_stationary_demand():
    Y, F = synthetic(n_series=200, n_weeks=400, seed=3)
    E = errors(Y, F)
    hits = []
    for t in range(200, 390, 5):
        S = order_up_to("empirical", Y, F, E, t, 0.8)
        hits.append((S >= Y[:, t + 1 : t + 4].sum(axis=1)).mean())
    # finite-sample correction and rounding up to whole units make the level slightly conservative
    assert 0.78 < np.mean(hits) < 0.87


def test_levels_increase_with_quantile_and_exceed_point():
    Y, F = synthetic()
    E = errors(Y, F)
    t = 150
    point = order_up_to("point", Y, F, E, t, 0.5)
    for method in ("normal", "empirical", "pooled"):
        lo = order_up_to(method, Y, F, E, t, 0.6)
        hi = order_up_to(method, Y, F, E, t, 0.95)
        assert (hi >= lo).all() and hi.mean() > point.mean()


def test_conformal_quantile_never_below_plain_quantile():
    x = np.random.default_rng(0).normal(size=(5, 52))
    assert (conformal_quantile(x, 0.9) >= np.quantile(x, 0.9, axis=1)).all()


def test_oracle_matches_actual_demand():
    Y, F = synthetic()
    S = order_up_to("oracle", Y, F, errors(Y, F), 100, 0.5)
    assert np.array_equal(S, Y[:, 101:104].sum(axis=1))
