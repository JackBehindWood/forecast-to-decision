Test year: weeks 221..272 of the weekly M5 series (400 series, seed 0); holding cost 1 per unit-week, shortage cost 9 per unit. Each policy's service quantile q is chosen on the 56 weeks before the test year.

## 1. Fixed lead time of 2 weeks, lost sales, SES forecasts

|           |     q |   cost_per_unit |   fill_rate |   avg_inventory |   coverage | cost_vs_normal          |
|:----------|------:|----------------:|------------:|----------------:|-----------:|:------------------------|
| point     | 0.500 |           2.098 |       0.846 |        5317.481 |      0.556 | +0.307 [+0.282, +0.331] |
| normal    | 0.700 |           1.791 |       0.917 |        7772.250 |      0.750 | -                       |
| empirical | 0.700 |           1.801 |       0.919 |        7971.865 |      0.760 | +0.010 [-0.001, +0.022] |
| pooled    | 0.750 |           1.784 |       0.926 |        8297.865 |      0.771 | -0.008 [-0.029, +0.015] |
| oracle    | 0.500 |           0.000 |       1.000 |           0.000 |    nan     | -1.791 [-1.933, -1.656] |

## 2. Calibration: share of decisions where the level covered the actual demand (test year)

|     q |   empirical |   normal |   pooled |
|------:|------------:|---------:|---------:|
| 0.500 |       0.568 |    0.556 |    0.544 |
| 0.600 |       0.656 |    0.658 |    0.629 |
| 0.700 |       0.760 |    0.750 |    0.725 |
| 0.750 |       0.792 |    0.794 |    0.771 |
| 0.800 |       0.843 |    0.833 |    0.814 |
| 0.850 |       0.893 |    0.870 |    0.860 |
| 0.900 |       0.926 |    0.907 |    0.904 |
| 0.950 |       0.974 |    0.944 |    0.951 |
| 0.980 |       0.974 |    0.968 |    0.978 |

## 3. Forecast model by policy (q tuned per cell)

|                                  |     q |   cost_per_unit |   fill_rate |   avg_inventory |
|:---------------------------------|------:|----------------:|------------:|----------------:|
| ('SES', 'point')                 | 0.500 |           2.098 |       0.846 |        5317.481 |
| ('SES', 'normal')                | 0.700 |           1.791 |       0.917 |        7772.250 |
| ('SES', 'empirical')             | 0.700 |           1.801 |       0.919 |        7971.865 |
| ('SES', 'pooled')                | 0.750 |           1.784 |       0.926 |        8297.865 |
| ('WindowAvg8', 'point')          | 0.500 |           2.078 |       0.839 |        4656.558 |
| ('WindowAvg8', 'normal')         | 0.700 |           1.777 |       0.912 |        7334.077 |
| ('WindowAvg8', 'empirical')      | 0.700 |           1.819 |       0.916 |        7880.519 |
| ('WindowAvg8', 'pooled')         | 0.700 |           1.810 |       0.903 |        6968.096 |
| ('SeasonalNaive52', 'point')     | 0.500 |           3.092 |       0.738 |        5481.423 |
| ('SeasonalNaive52', 'normal')    | 0.700 |           2.527 |       0.864 |        9661.231 |
| ('SeasonalNaive52', 'empirical') | 0.750 |           2.495 |       0.879 |       10429.038 |
| ('SeasonalNaive52', 'pooled')    | 0.700 |           2.589 |       0.842 |        8662.769 |

## 4. Uncertain lead time: 1, 2 or 3 weeks with probability 0.25, 0.5, 0.25 (policies marked _lt know the mix, the others plan for 2)

|              |     q |   cost_per_unit |   fill_rate |   avg_inventory | cost_vs_normal          |
|:-------------|------:|----------------:|------------:|----------------:|:------------------------|
| point        | 0.500 |           2.620 |       0.804 |        6340.423 | +0.337 [+0.305, +0.368] |
| normal       | 0.750 |           2.283 |       0.890 |        9574.327 | -                       |
| empirical    | 0.750 |           2.289 |       0.890 |        9612.077 | +0.006 [-0.005, +0.018] |
| empirical_lt | 0.700 |           2.325 |       0.882 |        9345.135 | +0.042 [+0.023, +0.059] |
| pooled       | 0.800 |           2.218 |       0.906 |       10192.096 | -0.065 [-0.095, -0.039] |
| pooled_lt    | 0.750 |           2.255 |       0.905 |       10419.096 | -0.028 [-0.060, -0.001] |

## 5. Backorders instead of lost sales (shortage cost per backlogged unit-week)

|           |     q |   cost_per_unit |   fill_rate |   avg_inventory | cost_vs_normal          |
|:----------|------:|----------------:|------------:|----------------:|:------------------------|
| point     | 0.500 |           3.491 |       0.720 |        4206.173 | +1.385 [+1.290, +1.491] |
| normal    | 0.800 |           2.106 |       0.912 |        9087.692 | -                       |
| empirical | 0.800 |           2.112 |       0.918 |        9564.731 | +0.006 [-0.013, +0.027] |
| pooled    | 0.800 |           2.162 |       0.906 |        8828.154 | +0.056 [+0.011, +0.105] |
