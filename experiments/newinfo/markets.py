"""Prediction-market (Polymarket) race-winner prices vs the model, on the races
that had a market. Prices are the last trade before the race start (post-quali)
and ~52h before the start (pre-quali). Unlisted drivers share the leftover mass.
Blends are fitted walk-forward: each race uses a weight chosen only on earlier
market races."""
import os, sys, re
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "reports", "newinfo")
NAMES = {"Russel": "george-russell"}

def load_market(mode):
    rows = []
    if mode == "post_quali_3h":
        for line in open(ROOT + "/data/markets/polymarket_winner_3h.txt"):
            rid, rest = line.strip().split(":", 1)
            for tok in rest.split():
                name, v = tok.split("=")
                rows.append((int(rid), name, float(v)))
        return pd.DataFrame(rows, columns=["raceId", "name", "p"])
    for line in open(ROOT + "/data/markets/polymarket_winner_raw.txt"):
        rid, rest = line.strip().split(":", 1)
        for tok in rest.split():
            name, v = tok.split("=")
            a, b = v.split("/")
            val = a if mode == "post_quali" else b
            rows.append((int(rid), name, float(val) if val else np.nan))
    return pd.DataFrame(rows, columns=["raceId", "name", "p"])

def attach(preds, mkt):
    out = []
    for rid, g in preds.groupby("raceId"):
        m = mkt[mkt.raceId == rid].dropna(subset=["p"])
        if m.empty or m.p.sum() < 0.5:
            continue
        g = g.copy()
        last = {d.split("-")[-1] if not d.endswith("-jr") else d.split("-")[-2]: d for d in g.driverId}
        last.update({"Hülkenberg": "nico-hulkenberg"})
        pm = {}
        for _, r in m.iterrows():
            key = r["name"]
            d = NAMES.get(key) or last.get(key.lower()) or last.get(key)
            if key == "Other" or d is None:
                continue
            pm[d] = pm.get(d, 0) + r.p
        listed = sum(pm.values())
        unl = [d for d in g.driverId if d not in pm]
        rest = max(1.0 - listed, 0.01 * len(unl)) if unl else 0
        g["p_mkt"] = g.driverId.map(pm)
        g.loc[g.p_mkt.isna(), "p_mkt"] = rest / max(len(unl), 1)
        g["p_mkt"] = g.p_mkt.clip(lower=5e-4)
        g["p_mkt"] /= g.p_mkt.sum()            # remove the overround
        out.append(g)
    return pd.concat(out)

def zs(x):
    x = np.asarray(x, float); s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1)

def evaluate(mode, base="base"):
    preds = pd.read_csv(f"{RES}/{base}__{mode.replace('_3h', '')}_preds.csv")
    df = attach(preds, load_market(mode))
    races = df.drop_duplicates("raceId")[["raceId"]].reset_index(drop=True)
    ws = np.linspace(0, 3, 13)
    per = []
    for rid, g in df.groupby("raceId", sort=False):
        o = g.order.to_numpy()
        ms = zs(g.score); lm = zs(np.log(g.p_mkt))
        r = {"raceId": rid, "season": g.season.iloc[0]}
        r["sp_model"] = spearmanr(-g.score, o).statistic
        r["sp_market"] = spearmanr(-np.log(g.p_mkt) + 1e-9 * np.arange(len(g)), o).statistic
        for w in ws:
            r[f"sp_blend{w:.2f}"] = spearmanr(-(ms + w * lm), o).statistic
        win = g.order == 1
        r["ll_model"] = -np.log(max(g.loc[win, "p_win"].iloc[0], 1e-4)) if win.any() else np.nan
        r["ll_market"] = -np.log(g.loc[win, "p_mkt"].iloc[0]) if win.any() else np.nan
        r["win_model"] = float(g.loc[g.score.idxmax(), "order"] == 1)
        r["win_market"] = float(g.loc[g.p_mkt.idxmax(), "order"] == 1)
        # logarithmic pooling of the two winner probabilities, weights fitted later
        r["_lp"] = (np.log(g.p_win.clip(1e-4)).to_numpy(), np.log(g.p_mkt).to_numpy(), win.to_numpy())
        per.append(r)
    t = pd.DataFrame(per)
    # walk-forward choice of the blend weight (first 8 races: equal weight 1)
    chosen, wf, ll_pool = [], [], []
    grid = [(a, b) for a in np.linspace(0, 1.5, 7) for b in np.linspace(0, 1.5, 7)]
    def pool_ll(rows, a, b):
        s = 0
        for lm_, lk, win in rows:
            z = a * lm_ + b * lk; z -= z.max(); p = np.exp(z) / np.exp(z).sum()
            s -= np.log(max(p[win][0], 1e-4)) if win.any() else 0
        return s
    for i in range(len(t)):
        past = t.iloc[:i]
        if i < 8:
            w = 1.0; ab = (0.5, 0.5)
        else:
            w = max(ws, key=lambda w: past[f"sp_blend{w:.2f}"].mean())
            ab = min(grid, key=lambda ab: pool_ll(past["_lp"], *ab))
        chosen.append(w); wf.append(t.loc[i, f"sp_blend{w:.2f}"])
        ll_pool.append(pool_ll([t.loc[i, "_lp"]], *ab))
    t["w_chosen"], t["sp_blend_wf"], t["ll_pool_wf"] = chosen, wf, ll_pool
    return t.drop(columns=["_lp"])

def boot(d, B=10000, seed=0):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed); bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()

if __name__ == "__main__":
    for mode in sys.argv[1:] or ["post_quali"]:
        t = evaluate(mode)
        t.to_csv(f"{RES}/markets__{mode}_races.csv", index=False)
        print(f"\n== {mode}: {len(t)} races with a market ==")
        for c in ["sp_model", "sp_market", "sp_blend1.00", "sp_blend_wf", "win_model", "win_market", "ll_model", "ll_market", "ll_pool_wf"]:
            print(f"{c:14s} {t[c].mean():.4f}")
        print("blend weights chosen:", pd.Series(t.w_chosen).value_counts().to_dict())
        for a, b in [("sp_market", "sp_model"), ("sp_blend_wf", "sp_model"), ("win_market", "win_model")]:
            m, lo, hi, p = boot(t[a] - t[b]); print(f"{a} - {b}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f}")
        for a, b in [("ll_market", "ll_model"), ("ll_pool_wf", "ll_model")]:
            m, lo, hi, p = boot(t[b] - t[a]); print(f"{b} - {a} (log-loss gain): {m:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f}")
