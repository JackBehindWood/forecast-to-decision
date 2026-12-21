"""Run the full experiment: `uv run python -m f2d.experiment`.

Question: does turning a forecast distribution into stock levels beat the point-forecast
and textbook-normal safety stock, measured in cost and service level?

Design. Weekly demand of a seeded sample of M5 series. Forecasts are rolling-origin, so
no policy sees the future. The service quantile q of every policy is chosen on a
validation year (the 52 + 4 weeks before the test year) and then fixed for the test year.
"""

from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import N_WEEKS, load_m5
from .forecast import HORIZON, forecast_array
from .policies import actual_cover, cum_errors, order_up_to
from .simulate import SimResult, simulate

WARMUP, SCORED = 4, 52
N_STEPS = WARMUP + SCORED
T_EVAL = N_WEEKS - HORIZON  # the last 4 weeks only score forecasts, they are never simulated
TEST_FIRST = T_EVAL - N_STEPS
VAL_FIRST = TEST_FIRST - N_STEPS
LEAD_TIMES, LEAD_PROBS = (1, 2, 3), (0.25, 0.5, 0.25)
K = 52
FIRST_CUTOFF = VAL_FIRST - 1 - (max(LEAD_TIMES) + 1) - K + 1
HOLDING, SHORTAGE = 1.0, 9.0
Q_GRID = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98)


@dataclass(frozen=True)
class Block:
    first_week: int  # first simulated week
    end: int  # one past the last simulated week


VAL, TEST = Block(VAL_FIRST, TEST_FIRST), Block(TEST_FIRST, T_EVAL)


def get_forecasts(weekly: np.ndarray, cache: Path) -> dict[str, np.ndarray]:
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    F = forecast_array(weekly, FIRST_CUTOFF)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(F))
    return F


class Runner:
    def __init__(self, Y: np.ndarray, F: np.ndarray, seed: int):
        self.Y, self.F = Y, F
        self.E = {L: cum_errors(Y, F, L) for L in LEAD_TIMES}
        self.seed = seed
        self._levels: dict[tuple, np.ndarray] = {}

    def levels(self, method: str, q: float, block: Block) -> np.ndarray:
        key = (method, q, block)
        if key not in self._levels:
            self._levels[key] = np.stack(
                [
                    order_up_to(method, self.Y, self.F, self.E, block.first_week - 1 + i, q, lead_probs=LEAD_PROBS, K=K)
                    for i in range(N_STEPS)
                ],
                axis=1,
            )
        return self._levels[key]

    def lead_times(self, block: Block, random_lt: bool) -> np.ndarray:
        shape = (N_STEPS, self.Y.shape[0])
        if not random_lt:
            return np.full(shape, 2)
        rng = np.random.default_rng([self.seed, block.first_week])
        return rng.choice(LEAD_TIMES, p=LEAD_PROBS, size=shape)

    def run(self, method: str, q: float, block: Block, random_lt: bool = False, backorders: bool = False) -> SimResult:
        S = self.levels(method, q, block)
        return simulate(
            self.Y[:, : block.end], S, block.first_week, self.lead_times(block, random_lt), HOLDING, SHORTAGE, backorders, WARMUP
        )

    def coverage(self, method: str, q: float, block: Block, L: int = 2) -> float:
        S = self.levels(method, q, block)
        return float(np.mean([(S[:, i] >= actual_cover(self.Y, block.first_week - 1 + i, L)).mean() for i in range(N_STEPS)]))

    def tune(self, method: str, **mode) -> float:
        """The quantile with the lowest cost per unit of demand on the validation year."""
        costs = {}
        for q in Q_GRID:
            res = self.run(method, q, VAL, **mode)
            costs[q] = res.cost.sum() / res.demand.sum()
        return min(costs, key=costs.get)

    def tuned(self, method: str, **mode) -> tuple[float, SimResult]:
        q = 0.5 if method in ("point", "oracle") else self.tune(method, **mode)
        return q, self.run(method, q, TEST, **mode)


def summarise(res: SimResult) -> dict[str, float]:
    return {
        "cost_per_unit": res.cost.sum() / res.demand.sum(),
        "fill_rate": res.served.sum() / res.demand.sum(),
        "avg_inventory": res.avg_inventory.sum(),
    }


def boot_diff(a: SimResult, b: SimResult, n_boot: int = 2000, seed: int = 0) -> str:
    """Paired bootstrap over series of the difference in cost per unit, a minus b."""
    rng = np.random.default_rng(seed)
    n = len(a.demand)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = (a.cost[idx].sum(1) / a.demand[idx].sum(1)) - (b.cost[idx].sum(1) / b.demand[idx].sum(1))
    point = a.cost.sum() / a.demand.sum() - b.cost.sum() / b.demand.sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def table(runner: Runner, methods: tuple[str, ...], reference: str, **mode) -> pd.DataFrame:
    rows, sims = {}, {}
    for m in methods:
        q, res = runner.tuned(m, **mode)
        sims[m] = res
        row = {"q": q, **summarise(res)}
        if "random_lt" not in mode and "backorders" not in mode and m != "oracle":
            row["coverage"] = runner.coverage(m, q, TEST)
        rows[m] = row
    df = pd.DataFrame(rows).T
    df[f"cost_vs_{reference}"] = ["-" if m == reference else boot_diff(sims[m], sims[reference]) for m in df.index]
    return df


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(floatfmt=".3f")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    _, Y = load_m5(args.n_series, args.seed)
    print(f"{Y.shape[0]} series, {Y.shape[1]} weeks; validation weeks {VAL.first_week}..{VAL.end - 1}, test {TEST.first_week}..{TEST.end - 1}")
    forecasts = get_forecasts(Y, args.out / "cache" / f"forecasts_{args.n_series}_{args.seed}.pkl")
    run = {m: Runner(Y, F, args.seed) for m, F in forecasts.items()}
    r = run["SES"]
    header = (
        f"Test year: weeks {TEST.first_week + WARMUP}..{TEST.end - 1} of the weekly M5 series "
        f"({args.n_series} series, seed {args.seed}); holding cost {HOLDING:g} per unit-week, shortage cost {SHORTAGE:g} per unit. "
        "Each policy's service quantile q is chosen on the 56 weeks before the test year.\n"
    )
    report = [header]

    t1 = table(r, ("point", "normal", "empirical", "pooled", "oracle"), "normal")
    report += ["## 1. Fixed lead time of 2 weeks, lost sales, SES forecasts\n", md(t1), ""]
    t1.to_csv(args.out / "main.csv")

    frontier = []
    for method in ("normal", "empirical", "pooled"):
        for q in Q_GRID:
            frontier.append({"method": method, "q": q, **summarise(r.run(method, q, TEST)), "coverage": r.coverage(method, q, TEST)})
    ft = pd.DataFrame(frontier)
    ft.to_csv(args.out / "frontier.csv", index=False)
    report += ["## 2. Calibration: share of decisions where the level covered the actual demand (test year)\n",
               md(ft.pivot(index="q", columns="method", values="coverage")), ""]
    point = summarise(r.run("point", 0.5, TEST))
    plot_frontier(ft, point, args.out / "frontier.png", len(Y))

    rows = {}
    for model in forecasts:
        for method in ("point", "normal", "empirical", "pooled"):
            q, res = run[model].tuned(method)
            rows[(model, method)] = {"q": q, **summarise(res)}
    t3 = pd.DataFrame(rows).T
    t3.index.names = ["model", "policy"]
    report += ["## 3. Forecast model by policy (q tuned per cell)\n", md(t3), ""]
    t3.to_csv(args.out / "models.csv")

    t4 = table(r, ("point", "normal", "empirical", "empirical_lt", "pooled", "pooled_lt"), "normal", random_lt=True)
    report += ["## 4. Uncertain lead time: 1, 2 or 3 weeks with probability 0.25, 0.5, 0.25 (policies marked _lt know the mix, the others plan for 2)\n", md(t4), ""]
    t4.to_csv(args.out / "lead_time.csv")

    t5 = table(r, ("point", "normal", "empirical", "pooled"), "normal", backorders=True)
    report += ["## 5. Backorders instead of lost sales (shortage cost per backlogged unit-week)\n", md(t5), ""]
    t5.to_csv(args.out / "backorders.csv")

    (args.out / "results.md").write_text("\n".join(report))
    print("\n".join(report))


def plot_frontier(ft: pd.DataFrame, point: dict[str, float], path: Path, n_series: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for method, style in (("normal", "s--"), ("empirical", "o-"), ("pooled", "d-")):
        d = ft[ft.method == method]
        ax.plot(d.avg_inventory, 100 * d.fill_rate, style, label=f"{method} quantile", ms=4)
    ax.plot([point["avg_inventory"]], [100 * point["fill_rate"]], "k^", label="point forecast")
    ax.set_xlabel(f"average units on hand ({n_series} series)")
    ax.set_ylabel("fill rate (%)")
    ax.set_title("Service versus stock, lost sales, lead time 2 weeks (test year)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
