"""Walk-forward backtest: for every race in the test seasons, train only on
races that happened before it, predict it, and score the prediction."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .model import RacePredictor

log = logging.getLogger(__name__)


def race_metrics(g: pd.DataFrame, order_col: str = "pred_order") -> dict:
    """Metrics for one race. `g` must contain the actual `order` and a predicted order."""
    g = g.sort_values(order_col)
    actual = g["order"].to_numpy()
    pred = g[order_col].to_numpy()
    top = lambda col, k: set(g.nsmallest(k, col)["driverId"])
    m = {
        "spearman": spearmanr(pred, actual).statistic,
        "mae": float(np.mean(np.abs(pred - actual))),
        "winner": float(top(order_col, 1) == top("order", 1)),
        "podium_hits": len(top(order_col, 3) & top("order", 3)) / 3,
        "top10_hits": len(top(order_col, 10) & top("order", 10)) / 10,
    }
    if "p_win" in g:
        winner = g.loc[g["order"] == 1]
        pw = float(winner["p_win"].iloc[0]) if len(winner) else np.nan
        m["winner_logloss"] = -np.log(max(pw, 1e-4))
        on_pod = (g["order"] <= 3).astype(float)
        m["podium_brier"] = float(np.mean((g["p_podium"] - on_pod) ** 2))
    return m


def baseline_orders(g: pd.DataFrame, mode: str) -> dict[str, np.ndarray]:
    """Simple baselines to beat."""
    out = {}
    rank = lambda s: s.rank(method="first", na_option="bottom").to_numpy()
    if mode == "post_quali":
        out["grid order"] = rank(g["grid_pct"])
        out["quali order"] = rank(g["q_pct"])
    out["recent form (last 3)"] = rank(g["d_finish_s"])
    out["championship order"] = rank(-g["d_season_pts_share"].fillna(-1))
    out["practice pace"] = rank(g["fp_gap_best"])
    return out


def run_backtest(features: pd.DataFrame, seasons: list[int], mode: str = "post_quali",
                 retrain_every: int = 1, min_train_seasons: int = 3,
                 make_model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-race metrics incl. baselines, per-driver predictions)."""
    df = features.dropna(subset=["order"]).sort_values(["date", "raceId"])
    test_races = df[df["season"].isin(seasons)]["raceId"].drop_duplicates().tolist()
    rows, preds = [], []
    model = None
    for i, rid in enumerate(test_races):
        race_date = df.loc[df["raceId"] == rid, "date"].iloc[0]
        train = df[df["date"] < race_date]
        if train["season"].nunique() < min_train_seasons:
            continue
        if model is None or i % retrain_every == 0:
            model = (make_model or RacePredictor)(mode=mode).fit(train)
        # shuffle rows: results are stored in finishing order, and a baseline
        # that breaks ties by row order would otherwise peek at the answer
        test = df[df["raceId"] == rid].sample(frac=1, random_state=i)
        p = model.predict(test, n_sims=5000)
        preds.append(p)
        meta = {"raceId": rid, "season": int(test["season"].iloc[0]), "date": race_date,
                "circuitId": test["circuitId"].iloc[0]}
        rows.append({**meta, "method": "model", **race_metrics(p)})
        for name, order in baseline_orders(p, mode).items():
            base = p.drop(columns=["p_win", "p_podium", "p_points", "exp_pos"]).assign(_b=order)
            rows.append({**meta, "method": name, **race_metrics(base, "_b")})
        if (i + 1) % 10 == 0:
            log.info("backtest %s: %d/%d races", mode, i + 1, len(test_races))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("spearman", "mae", "winner", "podium_hits", "top10_hits",
                        "winner_logloss", "podium_brier") if c in metrics]
    s = metrics.groupby("method")[cols].mean()
    s.insert(0, "races", metrics.groupby("method").size())
    return s.sort_values("spearman", ascending=False)
