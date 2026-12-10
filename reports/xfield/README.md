# Cross-field techniques and a lap-by-lap simulator (Dec 2026)

Same walk-forward backtest as the production model: 115 races, 2022-2026, each
race predicted only from data available before it. `d_spearman` is the paired
difference vs the current model, with a 95% bootstrap interval over races
(10,000 resamples). With ~20 variants tested, a one-sided p of 0.04 is not
significant after correcting for multiple comparisons.

## After qualifying

| Variant | Field it comes from | Spearman | vs current (95% CI) | Winner | Winner log-loss |
|---|---|---|---|---|---|
| Current model (Ridge + LightGBM + grid) | | 0.6805 | | 54.8% | 1.234 |
| Simulator + current model, 50/50 | | 0.6851 | +0.005 [-0.001, +0.010] | 52.2% | 1.222 |
| Lap-by-lap simulator, with weekend tyre wear | motorsport engineering | 0.6834 | +0.003 [-0.005, +0.011] | 50.4% | 1.320 |
| Lap-by-lap simulator, track temperature | | 0.6828 | +0.002 [-0.006, +0.010] | 48.7% | 1.318 |
| Lap-by-lap simulator, basic | | 0.6827 | +0.002 [-0.006, +0.010] | 47.8% | 1.314 |
| Simulator without practice long runs | | 0.6819 | +0.001 [-0.007, +0.010] | 50.4% | 1.310 |
| Kalman driver + car ratings | tracking / state-space | 0.6817 | +0.001 [-0.001, +0.003] | 54.8% | 1.241 |
| LambdaMART ranker | web search | 0.6813 | +0.001 [-0.002, +0.004] | 57.4% | 1.208 |
| Rank-ordered logit (Plackett-Luce) | econometrics | 0.6807 | +0.000 [-0.003, +0.004] | 56.5% | 1.243 |
| DNF hazard model | survival analysis | 0.6805 | 0 (order unchanged) | 54.8% | 1.232 |
| Weng-Lin (TrueSkill-style) ratings | online gaming | 0.6804 | -0.000 [-0.002, +0.002] | 56.5% | 1.237 |
| All ratings together | | 0.6801 | -0.000 [-0.003, +0.002] | 53.0% | 1.239 |
| Multiplayer Elo | chess | 0.6799 | -0.001 [-0.002, +0.001] | 56.5% | 1.231 |
| Learned blend weights | meteorology (ensemble forecasting) | 0.6787 | -0.002 [-0.004, +0.001] | 55.7% | 1.212 |
| Simulator with team-specific tyre wear | | 0.6753 | -0.005 | 49.6% | 1.412 |

Before qualifying: current 0.6334; rank-ordered logit 0.6345 (+0.001); ratings,
LambdaMART all slightly lower (-0.002 to -0.003).

Conformal intervals (Mondrian split conformal on the predicted position, last 40
races as calibration): nominal 80% band covers 85.7% at 11.8 places wide, vs the
model's own simulated band 87.6% at 12.7 places.

Rating and simulator knobs were tuned only on 2016-2021 (simulator: 2021), never
on the test seasons. Files: `<variant>__<mode>.csv` (per race), `compare_*.csv`
(bootstrap tables), scripts in `experiments/xfield_runs/`.
