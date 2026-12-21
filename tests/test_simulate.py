import numpy as np

from f2d.simulate import simulate


def _run(Y, S, L=2, **kw):
    n_series, n_weeks = Y.shape
    first = n_weeks - S.shape[1]
    lt = np.full((S.shape[1], n_series), L)
    return simulate(Y, S, first, lt, warmup=kw.pop("warmup", 0), **kw)


def test_huge_stock_serves_everything_and_costs_only_holding():
    Y = np.full((3, 20), 5.0)
    S = np.full((3, 10), 1000.0)
    r = _run(Y, S)
    assert r.served.sum() == r.demand.sum()
    assert r.shortage_cost.sum() == 0 and r.holding_cost.sum() > 0


def test_zero_stock_loses_all_demand():
    Y = np.full((2, 12), 4.0)
    r = _run(Y, np.zeros((2, 8)), shortage=9.0)
    assert r.served.sum() == 0
    assert np.allclose(r.shortage_cost, 9.0 * r.demand)
    assert r.holding_cost.sum() == 0


def test_order_arrives_after_lead_time():
    # Constant demand 1, S = 3 weeks of demand, lead time 2: base-stock keeps exactly
    # enough, so no demand is lost and stock never goes negative.
    Y = np.ones((1, 30))
    S = np.full((1, 20), 3.0)
    r = _run(Y, S, L=2)
    assert r.served.sum() == r.demand.sum()
    assert r.avg_inventory[0] < 3.0


def test_stock_balance_and_non_negativity_random_demand():
    rng = np.random.default_rng(1)
    Y = rng.poisson(6, size=(50, 60)).astype(float)
    S = np.full((50, 40), 25.0)
    for backorders in (False, True):
        r = _run(Y, S, backorders=backorders)
        assert (r.served <= r.demand + 1e-9).all()
        assert (r.avg_inventory >= 0).all()
        assert (r.holding_cost >= 0).all() and (r.shortage_cost >= 0).all()


def test_backorders_cost_more_when_shortage_persists():
    Y = np.full((1, 12), 4.0)
    lost = _run(Y, np.zeros((1, 8)), shortage=1.0)
    back = _run(Y, np.zeros((1, 8)), shortage=1.0, backorders=True)
    assert back.shortage_cost[0] > lost.shortage_cost[0]  # backlog is charged every week it stays open
