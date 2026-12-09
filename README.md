# 🏎️ F1 Race Predictor

Predicts the finishing order of a Formula 1 Grand Prix, with calibrated
**win / podium / points probabilities** for every driver. Works before
qualifying (form + practice pace) and after qualifying (adds the real grid).

**Live demo:** [Hugging Face Spaces](https://huggingface.co/spaces/Tryfonas/F1_Race_Predictor)

## Quick start

```bash
pip install -r requirements.txt
python -m f1predictor update        # first run: downloads data (~15 s) and caches weather
python -m f1predictor predict       # next race on the calendar
streamlit run app.py                # web app
```

More CLI examples:

```bash
python -m f1predictor predict --season 2026 --round 23                 # a past race, out-of-sample
python -m f1predictor predict --season 2026 --round 23 --mode pre_quali
python -m f1predictor backtest --seasons 2024 2025 2026                # re-run the accuracy report
python -m pytest -q                                                    # offline tests (pip install -r requirements-dev.txt)
```

## How accurate is it?

Every race from **2022 to 2026 (115 races)** was predicted by a model trained
only on the races before it (walk-forward, no peeking), then scored against
the real result and against simple baselines. Full per-race numbers are in
[`reports/`](reports/).

**After qualifying**

| Method | Races | Rank corr. ↑ | Mean pos. error ↓ | Winner hit ↑ | Podium hits ↑ | Top-10 hits ↑ | Winner log-loss ↓ | Podium Brier ↓ |
|---|---|---|---|---|---|---|---|---|
| **model** | 115 | 0.680 | 3.24 | 55% | 67% | 80% | 1.234 | 0.068 |
| quali order | 115 | 0.658 | 3.37 | 58% | 64% | 78% | – | – |
| grid order | 115 | 0.633 | 3.48 | 57% | 66% | 77% | – | – |
| championship order | 115 | 0.613 | 3.78 | 47% | 57% | 76% | – | – |
| recent form (last 3) | 115 | 0.595 | 3.85 | 43% | 55% | 75% | – | – |
| practice pace | 115 | 0.552 | 4.12 | 42% | 50% | 73% | – | – |

**Before qualifying**

| Method | Races | Rank corr. ↑ | Mean pos. error ↓ | Winner hit ↑ | Podium hits ↑ | Top-10 hits ↑ | Winner log-loss ↓ | Podium Brier ↓ |
|---|---|---|---|---|---|---|---|---|
| **model** | 115 | 0.633 | 3.62 | 45% | 55% | 77% | 1.471 | 0.081 |
| championship order | 115 | 0.606 | 3.81 | 46% | 56% | 76% | – | – |
| recent form (last 3) | 115 | 0.595 | 3.85 | 43% | 55% | 75% | – | – |
| practice pace | 115 | 0.551 | 4.13 | 37% | 50% | 73% | – | – |

How to read it:

* **Rank corr.** is the Spearman correlation between predicted and actual
  finishing order (1 = perfect). The model beats starting on the grid order
  by about 0.05 and cuts the average position error from 3.5 to 3.2 places.
* **Winner hit**: F1 winners mostly start from pole, so "pole wins" is a tough
  baseline; the model matches it within noise (55% vs 58%) while being much
  better on the rest of the order. Picking the winner before qualifying lands
  45% of the time.
* **Probabilities are calibrated.** When the model says 20–30% podium chance,
  it happened 21% of the time; for ~60% podium it happened 66%; drivers given
  ~88% to score points did so 89% of the time. Winner log-loss 1.23 compares
  with 3.0 for a uniform guess.
* F1 has a lot of irreducible randomness (crashes, safety cars, strategy), so
  no model gets close to a perfect order. Season-by-season the model was
  ahead of qualifying order in every one of the five seasons on rank
  correlation and position error.

## What goes into a prediction

**Data**

* [F1DB](https://github.com/f1db/f1db): open database updated hours after each
  session. Race results, starting grids (with penalties), qualifying lap
  times, all practice sessions, sprints, retirements and the full calendar
  including next season. Kept as a sparse git checkout in `data/f1db`.
* [Open-Meteo](https://open-meteo.com): race-window rain, temperature and wind
  from the historical archive for past races and the 16-day forecast for the
  next race. Cached in `data/weather_history.csv`. No API keys needed.

**Features** (all computed strictly from information available before the
race, about 60 in total)

* Driver form: short and long exponentially weighted finishing position,
  qualifying position and gap to pole, points, positions gained, retirements,
  head-to-head against the team-mate, championship share, circuit-specific
  over/under-performance, wet-weather over/under-performance.
* Team form: same idea at constructor level (car pace), with the history
  discounted at regulation resets (2014, 2017, 2022, 2026).
* This weekend: practice pace (gap to fastest), team's best practice gap,
  sprint result, qualifying position and gap, grid slot, grid penalty, pit-lane
  start.
* Track: street circuit, how much grid order has historically mattered there,
  typical retirement rate, laps; weather.

**Model**

* Ridge regression + a shallow LightGBM (Huber loss, monotone constraints so a
  worse grid slot can never improve the prediction) + a small grid/championship
  prior, blended per race. Older seasons are down-weighted.
* 20,000 Monte-Carlo races per prediction: each driver can retire (base rate
  tuned by circuit and team reliability), the rest are ordered with a
  Plackett-Luce model whose temperature is fitted on recent held-out races.
  That's what makes the probabilities honest.

## Experiment: RaceBERT (transformer)

`f1predictor/bert.py` trains a BERT-style transformer encoder from scratch on
race data. Each race is a "sentence" and each driver a "token" (their pre-race
features), so self-attention lets every prediction depend on the rest of the
field. Like BERT it is first pre-trained by masking 15% of drivers and
reconstructing their features, then fine-tuned with a listwise ranking loss.

Same walk-forward backtest, 2022–2026, after qualifying (all models retrained
every 6 races):

| Model | Rank corr. ↑ | Mean pos. error ↓ | Winner hit ↑ | Podium hits ↑ | Top-10 hits ↑ | Winner log-loss ↓ |
|---|---|---|---|---|---|---|
| current ensemble | 0.680 | 3.25 | 58% | 66% | 80% | 1.254 |
| RaceBERT | 0.669 | 3.36 | 44% | 59% | 79% | 1.598 |
| RaceBERT + ensemble | 0.680 | 3.24 | 55% | 64% | 80% | 1.300 |

**Verdict:** RaceBERT learns real signal but doesn't beat the simpler
ensemble, and blending it in doesn't help either, so the app keeps the
ensemble. With ~280 races of training data a transformer overfits easily:
driver/team ID embeddings made it worse and were switched off, and smaller
models with early stopping did best. It's worth re-testing as more seasons
accumulate.
**Smarter hybrids.** I also tried feeding RaceBERT's score into the LightGBM
model, using its race-context embeddings as extra features, and a stacker that
learns how much to trust each part. Every season was predicted from earlier
seasons only. All of them land within ±0.003 rank correlation of the current
ensemble, which is well inside the noise (paired standard error ≈ 0.003); the
learned stacker gives RaceBERT a weight of 0–0.2. Details:
`reports/hybrid_comparison_*_summary.csv` and `experiments/`. The most
promising next input is bookmaker odds, but no free historical F1 odds source
was found.

To run it:

```bash
pip install -r requirements-bert.txt
python -m f1predictor backtest --model bert --retrain-every 6 --modes post_quali
```

## Project layout

```
app.py                    Streamlit app (prediction + accuracy tabs)
f1predictor/
  data.py                 F1DB download + parsing to tables
  weather.py              Open-Meteo archive + forecast
  features.py             leak-free feature builder
  model.py                ensemble, probability calibration, simulation
  backtest.py             walk-forward evaluation + baselines
  bert.py                 RaceBERT transformer experiment (optional, needs torch)
  pipeline.py             predict_race() used by CLI and app
  __main__.py             CLI
reports/                  backtest outputs
tests/                    offline tests on synthetic data
```

## Notes

* The published backtest numbers above were produced without weather
  features (the environment they were generated in couldn't reach
  Open-Meteo). Weather is fetched automatically wherever it's reachable; run
  `python -m f1predictor backtest` to regenerate the report with it.
* Data is refreshed with `python -m f1predictor update` or the
  "Pull latest data" button in the app.
