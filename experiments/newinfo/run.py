"""Walk-forward backtest with extra feature tables merged in.
usage: run.py NAME MODE [table:col,col ...]"""
import sys, os, time, functools
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import pandas as pd
from f1predictor.backtest import run_backtest
from xfield import XPredictor
RES = os.path.join(ROOT, "reports", "newinfo")
name, mode = sys.argv[1], sys.argv[2]
f = pd.read_parquet(ROOT + "/data/cache/feats.parquet")
extra = []
for spec in sys.argv[3:]:
    tab, cols = spec.split(":")
    t = pd.read_parquet(ROOT + f"/data/cache/new_{tab}.parquet")
    cols = cols.split(",")
    f = f.merge(t[["raceId", "driverId"] + cols], on=["raceId", "driverId"], how="left")
    extra += cols
t0 = time.time()
m, p = run_backtest(f, [2022, 2023, 2024, 2025, 2026], mode, make_model=functools.partial(XPredictor, extra=extra))
m.to_csv(RES + f"/{name}__{mode}.csv", index=False)
p[["raceId", "season", "driverId", "pred_order", "order", "score", "p_win"]].to_csv(RES + f"/{name}__{mode}_preds.csv", index=False)
mm = m[m.method == "model"]
print(name, mode, round(time.time() - t0), "spearman %.4f winner %.3f podium %.3f logloss %.3f" % tuple(mm[c].mean() for c in ["spearman", "winner", "podium_hits", "winner_logloss"]), flush=True)
