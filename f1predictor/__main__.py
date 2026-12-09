"""Command line interface.

  python -m f1predictor update                 # refresh F1DB + weather cache
  python -m f1predictor predict                # next race (auto mode)
  python -m f1predictor predict --season 2026 --round 5 --mode pre_quali
  python -m f1predictor backtest --seasons 2024 2025 2026
  python -m f1predictor backtest --model bert --retrain-every 6 --modes post_quali
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import config
from .backtest import run_backtest, summarise
from .data import load_data
from .features import build_features
from .pipeline import predict_race
from .weather import update_history, weather_table


def _fmt_pct(x):
    return f"{x * 100:5.1f}%"


def cmd_update(args):
    data = load_data(update=True)
    hist = update_history(data.completed_races)
    print(f"F1DB @ {data.commit[:10]}: {len(data.completed_races)} races since {config.FIRST_SEASON}, "
          f"weather cached for {len(hist)} races")
    nr = data.next_race()
    if nr is not None:
        print(f"Next race: {nr['season']} round {nr['round']} - {nr['name']} ({nr['date'].date()})")


def cmd_predict(args):
    data = load_data(update=args.update)
    p = predict_race(data, args.season, args.round, args.mode, fetch_weather=not args.no_weather)
    r = p.race
    print(f"\n{r['name']}  ({r['date'].date()}, {r['circuitName']})")
    print(f"mode: {p.mode}  |  trained on {p.trained_on} races")
    if p.weather:
        print("weather: " + ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in p.weather.items()))
    t = p.table.drop(columns="driverId").copy()
    for c in ("p_win", "p_podium", "p_points"):
        t[c] = t[c].map(_fmt_pct)
    t["exp_pos"] = t["exp_pos"].round(1)
    print(t.to_string(index=False))


def cmd_backtest(args):
    data = load_data(update=args.update)
    wx = weather_table(data.completed_races, fetch=not args.no_weather)
    feats = build_features(data, weather=wx)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    make_model, suffix = None, ""
    if args.model != "ensemble":
        from functools import partial
        from .bert import BertRacePredictor   # needs: pip install -r requirements-bert.txt
        make_model = partial(BertRacePredictor, hybrid=args.model == "hybrid")
        suffix = f"_{args.model}"
    for mode in args.modes:
        metrics, preds = run_backtest(feats, args.seasons, mode, make_model=make_model,
                                      retrain_every=args.retrain_every)
        s = summarise(metrics)
        print(f"\n=== {mode} ({', '.join(map(str, args.seasons))}) ===")
        print(s.round(3).to_string())
        metrics.to_csv(out / f"backtest_{mode}{suffix}_races.csv", index=False)
        preds[["raceId", "season", "driverId", "pred_order", "order", "p_win", "p_podium",
               "p_points"]].to_csv(out / f"backtest_{mode}{suffix}_predictions.csv", index=False)
        s.round(4).to_csv(out / f"backtest_{mode}{suffix}_summary.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="f1predictor", description="F1 race predictor")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    u = sub.add_parser("update", help="refresh F1DB data and the weather cache")
    u.set_defaults(func=cmd_update)

    p = sub.add_parser("predict", help="predict a race (default: the next one)")
    p.add_argument("--season", type=int)
    p.add_argument("--round", type=int)
    p.add_argument("--mode", choices=["auto", "pre_quali", "post_quali"], default="auto")
    p.add_argument("--update", action="store_true", help="pull the latest F1DB data first")
    p.add_argument("--no-weather", action="store_true")
    p.set_defaults(func=cmd_predict)

    b = sub.add_parser("backtest", help="walk-forward backtest")
    b.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026])
    b.add_argument("--modes", nargs="+", default=["post_quali", "pre_quali"],
                   choices=["post_quali", "pre_quali"])
    b.add_argument("--out", default="reports")
    b.add_argument("--model", choices=["ensemble", "bert", "hybrid"], default="ensemble",
                   help="ensemble = the production model; bert/hybrid = RaceBERT experiment")
    b.add_argument("--retrain-every", type=int, default=1,
                   help="retrain after this many races (RaceBERT is slow: try 6)")
    b.add_argument("--update", action="store_true")
    b.add_argument("--no-weather", action="store_true")
    b.set_defaults(func=cmd_backtest)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
