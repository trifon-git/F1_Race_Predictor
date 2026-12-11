"""Bottom-up simulator vs the current model on the same 115 races: paired bootstrap, blends, pace-only."""
import os, sys, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from f1predictor.backtest import race_metrics
OUT = ROOT + "/reports/bottomup"
base_r = pd.read_csv(ROOT + "/reports/backtest_post_quali_races.csv")
base_p = pd.read_csv(ROOT + "/reports/backtest_post_quali_predictions.csv")
rng = np.random.default_rng(0)

def boot(d, B=10000):
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()

def metrics_from(p, col):
    rows = []
    for i, (rid, g) in enumerate(p.groupby("raceId")):
        g = g.sample(frac=1, random_state=i).copy()
        g["_o"] = g[col].rank(method="first")
        rows.append({"raceId": rid, **race_metrics(g, "_o")})
    return pd.DataFrame(rows).set_index("raceId")

ref = base_r[base_r.method == "model"].set_index("raceId")
variants = {}
for f in sorted(glob.glob(OUT + "/*__races.csv")):
    variants[os.path.basename(f).split("__")[0]] = pd.read_csv(f).set_index("raceId")
sim = pd.read_csv(OUT + "/sim__preds.csv")
m = sim.merge(base_p[["raceId", "driverId", "pred_order", "p_win", "p_podium"]].rename(
    columns={"pred_order": "base_order", "p_win": "base_win", "p_podium": "base_pod"}), on=["raceId", "driverId"])
m["pace_rank"] = m.groupby("raceId")["pace_pred"].rank()
variants["sim pace only (no race compile)"] = metrics_from(m, "pace_rank")
for w in (0.3, 0.5, 0.7):
    m[f"b{w}"] = w * m.groupby("raceId")["exp_pos_fin" if "exp_pos_fin" in m else "exp_pos"].rank() + (1 - w) * m["base_order"]
    variants[f"blend {int(w*100)}% sim + {int((1-w)*100)}% model"] = metrics_from(m, f"b{w}")
for name, b in [("quali order", "quali order"), ("grid order", "grid order")]:
    variants[name] = base_r[base_r.method == b].set_index("raceId")
rows = []
for name, v in variants.items():
    c = ref.index.intersection(v.index)
    d = (v.loc[c, "spearman"] - ref.loc[c, "spearman"]).to_numpy()
    lo, hi, p = boot(d)
    r = {"variant": name, "races": len(c), "spearman": v.loc[c, "spearman"].mean(), "vs_model": d.mean(),
         "ci95": f"[{lo:+.3f}, {hi:+.3f}]", "p_not_better": p, "winner": v.loc[c, "winner"].mean(),
         "podium": v.loc[c, "podium_hits"].mean()}
    if "winner_logloss" in v and v["winner_logloss"].notna().any():
        r["win_logloss"] = v.loc[c, "winner_logloss"].mean(); r["podium_brier"] = v.loc[c, "podium_brier"].mean()
    rows.append(r)
rows.append({"variant": "CURRENT MODEL", "races": len(ref), "spearman": ref.spearman.mean(), "vs_model": 0,
             "winner": ref.winner.mean(), "podium": ref.podium_hits.mean(), "win_logloss": ref.winner_logloss.mean(),
             "podium_brier": ref.podium_brier.mean()})
t = pd.DataFrame(rows).sort_values("spearman", ascending=False)
pd.set_option("display.width", 250)
print(t.round(4).to_string(index=False))
t.to_csv(OUT + "/compare_post_quali.csv", index=False)
s = variants["sim"].join(ref[["season", "spearman"]], rsuffix="_model").groupby("season")[["spearman", "spearman_model"]].mean()
print(s.round(3)); s.to_csv(OUT + "/by_season.csv")
