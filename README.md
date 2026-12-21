# forecast-to-decision

A forecast is only worth the decisions it improves. This repository turns forecasts from
[StatsForecast](https://github.com/Nixtla/statsforecast) into weekly stock levels and measures the result in
cost and service level, not in forecast accuracy.

**Question.** Given a point forecast and its past errors, how should the order-up-to level be set, and how much
does the way the safety stock is built change cost and fill rate?

## Setup

Retail demand from the public [M5](https://github.com/Mcompetitions/M5-methods) data set: 400 series (item and
store), picked at random with a fixed seed from those with at least 5 units a week and 200 active weeks, summed to
weekly demand. Periodic review, order-up-to policy, one review per week.

- **Forecasts.** Rolling origin: every model is refitted at every week using only data up to that week, so
  nothing sees the future (`f2d/forecast.py`). Models: SES, an 8-week moving average, seasonal naive (52 weeks).
- **Policies** (`f2d/policies.py`). Each sets the order-up-to level to the forecast of the protection interval
  (lead time plus one review week) plus a safety stock:
  - `point`: no safety stock.
  - `normal`: z-quantile times the RMSE of the last 52 protection-interval errors (the textbook rule).
  - `empirical`: the empirical quantile of those same 52 errors, with the finite-sample (n + 1) correction.
  - `pooled`: one quantile of the scale-normalised errors of all series, rescaled per series. It has far more
    samples for the tail than one series' 52 weeks.
  - `*_lt`: the same, mixed over a lead-time distribution.
  - `oracle`: knows the demand over the protection interval. It is a bound, not a policy.
- **Simulator** (`f2d/simulate.py`). Weekly, lost sales or backorders, lead time fixed at 2 weeks or random
  (1, 2 or 3 weeks with probability 0.25, 0.5, 0.25). Holding cost 1 per unit-week, shortage cost 9 per lost unit
  (or per backlogged unit-week). Orders arrive after the lead time.
- **Protocol.** The service quantile of each policy is chosen on a validation year (56 weeks) and then fixed for
  the test year (4 warm-up weeks, 52 scored weeks). Differences are paired bootstrap intervals over series
  (2,000 resamples, 95%).

## Results

Full tables are in [results/results.md](results/results.md), produced by one command (see below).

Fixed lead time, lost sales, SES forecasts, cost per unit of demand (lower is better):

| policy | q | cost | fill rate | difference to normal (95% interval) |
|:--|--:|--:|--:|:--|
| point | 0.50 | 2.098 | 84.6% | +0.307 [+0.282, +0.331] |
| normal | 0.70 | 1.791 | 91.7% | |
| empirical | 0.70 | 1.801 | 91.9% | +0.010 [-0.001, +0.022] |
| pooled | 0.75 | 1.784 | 92.6% | -0.008 [-0.029, +0.015] |

![service versus stock](results/frontier.png)

What the experiment shows, and what it does not:

1. **Any safety stock beats none.** Moving from the point forecast to a quantile policy cuts cost per unit of
   demand by about 15% and lifts the fill rate by seven points. This holds under backorders too.
2. **With a fixed lead time the shape of the error distribution barely matters.** Normal, empirical and pooled
   quantiles sit on the same cost and service frontier, and their intervals include zero. The textbook rule is
   hard to beat on these weekly series. The empirical level is a little over-covering.
3. **Lead-time uncertainty is where the pooled quantile helps.** With random lead times and tuned quantiles, the
   pooled policy is 0.065 cheaper than the normal rule (interval [-0.095, -0.039]). The empirical policy that mixes
   per-series lead-time samples (`empirical_lt`) is worse than plain `normal`: 52 samples per series are too few
   to mix three distributions. Under backorders the pooled policy is slightly worse than normal.
4. **The critical ratio is not the right quantile.** With shortage 9 and holding 1 the newsvendor ratio is 0.9,
   but the best quantile on validation is 0.7 to 0.8: a unit left over is held for several weeks, not one.
   Picking q from the textbook formula costs more than tuning it.
5. **The forecast model matters more than the policy.** Seasonal naive is about 40% more expensive than SES with
   every policy ([results/results.md](results/results.md), section 3).

## Limitations

- One data set (retail, weekly, mostly slow movers), one sample of 400 series and one test year. No claim about
  other demand patterns.
- Point forecasts and past errors only. No model was trained on decision cost, and no probabilistic model
  (quantile regression, conformal prediction on a global model) was compared.
- Single echelon, no capacity or minimum order, no price or promotion effects. The cost ratio of 9 to 1 is
  assumed, not estimated; it is one input in `f2d/experiment.py`.
- Lead-time distribution and its mix are assumed to be known to the `_lt` policies.
- Waste (perishability) is not modelled. Average units on hand stands in for working capital.
- Policy quantiles are tuned on one validation year, so results change with that choice.

## Run it

```bash
uv sync
uv run pytest                       # 19 tests: simulator invariants, no look-ahead, calibration
uv run python -m f2d.experiment     # downloads M5 (about 50 MB) on first use, about a minute
```

`--n-series` and `--seed` change the sample. Results land in `results/`; forecasts are cached in `results/cache/`.

## Layout

```
f2d/data.py        load M5, weekly aggregation, seeded series selection
f2d/forecast.py    rolling-origin StatsForecast forecasts as arrays [series, week, horizon]
f2d/policies.py    order-up-to levels from forecasts and past errors
f2d/simulate.py    periodic-review inventory simulator
f2d/experiment.py  protocol, tables, figure
tests/             invariants of the simulator, policies and data
```

MIT licence. The M5 data is not included; it is downloaded from its public source and carries its own terms.
