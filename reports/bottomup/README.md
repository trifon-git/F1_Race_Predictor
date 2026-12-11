# Bottom-up timing simulator

A different approach from the main model. Instead of learning the finishing order from
race-level features, it models each driver's individual timings and compiles the race:

1. **Lap-level decomposition** of every race and sprint since 2020 (`experiments/bottomup/timing.py`):
   lap time = base + fuel + compound offset + compound wear × tyre age + driver pace +
   dirty-air cost (< 1 s / 1–2 s behind) + noise, fitted with robust reweighting. It gives each
   driver's clean race pace, circuit wear and offsets, pit-lane loss per stop, the real
   safety-car/VSC lap pattern, the stop plans used, lap-1 gaps by grid slot and ~43,000
   "car within 2 s" overtaking situations.
2. **Pace forecast** (`predict.py`): a Kalman filter tracks each team's race pace and each
   driver's offset to his team (bigger jumps between seasons and at the 2022/2026 resets).
   A ridge regression fitted on earlier races combines that prior with this weekend's
   practice long runs, sprint pace and qualifying gap.
3. **Learned overtaking**: logistic model of "ahead one lap later" on expected pace
   advantage and gap, with a shrunk per-circuit offset.
4. **Per-team pit loss** from every timed stop in the last year (shrunk), on top of the
   circuit's pit-lane loss.
5. **Race replay Monte Carlo**: each simulation replays the safety-car pattern and stop plans
   of a real earlier race at the circuit, draws lap-1 gaps from the empirical start
   distribution, then runs the race lap by lap with lap noise, dirty air, stops and passes.

Walk-forward and leak-free: for a race on date *t* only sessions before *t* are used, plus
that weekend's practice, sprint and qualifying. `leakage_check.py` deletes every session on
or after race day and confirms the predictions are identical (5 races spread over 2022–26:
max difference 0.0). Race distance is the scheduled one (F1DB's `laps` is the distance
actually run, which would leak red-flag shortenings). Knobs were tuned on 2021 only.

## Result (115 races, 2022–26, after qualifying)

| Method | Rank corr. | vs model | 95% CI | Winner | Podium hits |
|---|---|---|---|---|---|
| 30% simulator + 70% current model | 0.684 | +0.003 | −0.000 … +0.006 | 56.5% | 66.4% |
| 50% simulator + 50% current model | 0.684 | +0.003 | −0.003 … +0.009 | 55.7% | 64.6% |
| **Current model** | **0.681** | – | – | 54.8% | 67.0% |
| Bottom-up simulator alone | 0.670 | −0.010 | −0.022 … +0.001 | 53.9% | 62.9% |
| … with overtaking skill per car and driver | 0.672 | −0.009 | | 55.7% | 62.9% |
| Qualifying order | 0.658 | −0.022 | | 58.3% | 64.1% |
| Simulator's pace forecast alone (no race compile) | 0.658 | −0.023 | | 48.7% | 60.0% |
| Grid order | 0.633 | −0.048 | | 57.4% | 65.8% |

Winner log-loss: simulator 1.369 vs model 1.234; podium Brier 0.071 vs 0.068.

By season (simulator vs model): 2022 0.593/0.608, 2023 0.643/0.650, 2024 0.744/0.758,
2025 0.648/0.667, 2026 0.718/0.712.

**Overtaking skill (added after):** attack and defence factors per car (team) and per driver
beyond his car, estimated from the last two years of "within 2 s" situations on top of pace,
gap and circuit, shrunk toward 0. Simulator with them: 0.672 (+0.0013 vs without, 95% CI
−0.001 … +0.003), winner 55.7% (+1.7 pts), winner log-loss 1.357 (−0.012). Kept, since it
costs nothing and explains passes, but it is not a significant gain.

Ablations (simulator alone; each within ±0.001 of 0.670): circuit-generic tyre wear,
circuit-generic pit loss, circuit-generic overtaking, no team pit-loss offsets.

**Verdict:** it does not beat the current model. It is better than qualifying or grid order,
and compiling the race adds a lot on top of the raw pace forecast (+0.013), but the
order is still about 0.01 worse than the model. The 30/70 blend's +0.003 is the same size
as every earlier "small gain" and is not significant after the many tests run on this
backtest. Its value is explanatory: strategy, pit loss, traffic and undercut calls per
driver, shown in the app's *Race engineer* tab.

## Files

- `experiments/bottomup/build_timing.py` – decompose every race/sprint (needs the private lap-data clone)
- `experiments/bottomup/run_backtest.py tune|test` – walk-forward backtest
- `experiments/bottomup/compare.py` – paired bootstrap vs the model, blends, by season
- `experiments/bottomup/leakage_check.py`
- `experiments/bottomup/engineer.py SEASON ROUND` – strategist report (JSON) for the app
- `experiments/bottomup/build_engineer.py [first_season]` – reports for every race
- `data/engineer/*.json` – derived per-race reports (no raw lap data)

## Refreshing the Race engineer tab after a weekend

On the machine with the lap data (FastF1 needs an F1 TV sign-in):

```
# 1. update the private lap-data repo (practice, sprint and race laps) as before
# 2. in this repo, with F1_LAP_DATA pointing at that clone:
python experiments/bottomup/build_base.py        # features from F1DB
python experiments/bottomup/build_timing.py      # lap decomposition cache (data/cache, not committed)
python experiments/bottomup/engineer.py 2027 1   # writes data/engineer/2027_01.json
git add data/engineer && git commit -m "Engineer report 2027 R1"
```

Only the JSON is committed: derived pace, wear, pit-loss and strategy numbers, never raw laps.
A report for an upcoming race can be built once qualifying is in F1DB; before the race
it has no "actual" column.
