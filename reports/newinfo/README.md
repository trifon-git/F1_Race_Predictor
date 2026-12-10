# New information sources (Dec 2026)

Earlier rounds (RaceBERT, ratings, Plackett-Luce, LambdaMART, simulator) changed
the model and found nothing. This round adds **new information** instead, on the
same walk-forward backtest (115 races 2022-26, baseline reproduced at 0.6805
after qualifying, 0.6334 before). Paired 95% bootstrap intervals over races.
~15 tests in total, so a single p-value needs to be below ~0.003 (Holm) to count.

## 1. Prediction-market odds (Polymarket race-winner markets)

Polymarket has a "who wins the Grand Prix" market for 58 races from mid-2024 on;
54 had trades before the start (51 at 3 h before). Prices came from the public
`prices-history` API and are stored in `data/markets/`. Unlisted drivers share
the leftover probability. Blend weights are fitted walk-forward (each race uses
only earlier market races).

| After qualifying (races with a market) | Model | Market | Model x market pooled |
|---|---|---|---|
| Winner log-loss, 15 min before start (54 races) | 1.383 | 1.238 | **1.208** (-0.175 [-0.35, -0.03], p=0.009) |
| Winner log-loss, 3 h before start (51 races) | 1.378 | 1.246 | **1.211** (-0.166 [-0.33, -0.02], p=0.014) |
| Favourite wins (3 h) | 47.1% | 54.9% | |
| Spearman, full order (3 h) | 0.686 | 0.574 | 0.688 (+0.002, n.s.) |

Before qualifying (~52 h out) the market is *worse* than the model
(log-loss 1.80 vs 1.70), and pooling does not help.

Reading: after qualifying the market knows something about *who wins* that our
features don't (race pace from long runs, strategy, penalties, weather
forecasts, team news). It knows nothing extra about the rest of the order (it
only prices the winner). The gain is large (~12% lower log-loss) and the same at
both snapshots, but 51-54 races is too few to clear the multiple-test bar.

## 2. Lap-timing information (FastF1 2020-26, private F1_lap_data repo)

| Variant (extra features) | After quali | vs base | Before quali | vs base |
|---|---|---|---|---|
| Race pace "expected finish": EWM of median clean-lap pace, driver + car | 0.6794 | -0.001 [-0.003, +0.001] | 0.6340 | +0.001 [-0.002, +0.004] |
| Luck: finish vs pace-implied finish | 0.6804 | -0.000 | | |
| Start skill: places gained on lap 1 | 0.6800 | -0.000 | | |
| This weekend's practice long-run pace | 0.6794 | -0.001 | 0.6303 | -0.003 |
| Track-similarity transfer (team quali residual at similar circuits) | 0.6801 | -0.000 | 0.6325 | -0.001 |
| All of the above | 0.6783 | -0.002 | 0.6328 | -0.001 |

None helps. Lap-derived pace is strongly correlated with the order
(rho 0.62) but adds nothing to grid + form: qualifying already encodes it.

## Files
`experiments/newinfo/` (lapfeats.py builds the tables, run.py runs a variant,
markets.py the market test, compare.py the paired bootstrap);
per-race results `reports/newinfo/*.csv`.
