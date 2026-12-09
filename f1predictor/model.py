"""Finishing-order model + calibrated win/podium/points probabilities.

Every past (race, driver) row is a training example and the target is the
classification order (1 = winner, DNFs ranked behind finishers). Three parts
are blended on a per-race standardised scale:

  * Ridge regression on standardised features (stable, hard to overfit)
  * a shallow LightGBM regressor with a Huber loss (robust to the long tail of
    DNF results) and monotone constraints (a worse grid slot can never improve
    the prediction), which captures non-linear effects
  * a simple prior: the starting grid after qualifying, or the drivers'
    championship order before qualifying

Older seasons are down-weighted (half-life 3 seasons). The choice of
components and settings came from walk-forward backtests (see backtest.py).

Probabilities come from Monte-Carlo sampling of a Plackett-Luce model over the
blended strengths. Its temperature is fitted on the most recent races held out
from training, so the probabilities are calibrated, not just the order.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import POST_QUALI, PRE_QUALI

warnings.filterwarnings("ignore", category=UserWarning)

GBM_PARAMS = dict(
    objective="huber", alpha=3.0, n_estimators=300, learning_rate=0.02, num_leaves=4,
    min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    reg_lambda=1.0, verbose=-1,
)
RIDGE_ALPHA = 10.0
PRIOR_WEIGHT = 0.5
CALIB_RACES = 25       # most recent races held out to fit the PL temperature
RECENCY_HALFLIFE_SEASONS = 3.0
# a worse value of these can only push the predicted finish back
MONOTONE_UP = {"q_pct", "grid_pct", "q_gap", "pitlane"}


def _zscore_by_race(values: np.ndarray, race_ids: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype=float))
    g = s.groupby(np.asarray(race_ids))
    return ((s - g.transform("mean")) / g.transform("std").replace(0, 1).fillna(1)).fillna(0).to_numpy()


def _sample_weights(df: pd.DataFrame, ref_season: int) -> np.ndarray:
    return (0.5 ** ((ref_season - df["season"]) / RECENCY_HALFLIFE_SEASONS)).to_numpy()


def prior_strength(df: pd.DataFrame, mode: str) -> np.ndarray:
    """Higher = better. Grid order after qualifying, championship order before."""
    if mode == "post_quali":
        return -df["grid_pct"].fillna(1.0).to_numpy()
    return df["d_season_pts_share"].fillna(df["c_season_pts_share"]).fillna(0.0).to_numpy()


@dataclass
class RacePredictor:
    mode: str = "post_quali"     # or "pre_quali"
    seed: int = 7
    beta: float = 1.0          # PL temperature for the whole order (top-5 fit)
    beta_win: float = 1.0      # sharper temperature for the winner (top-1 fit)
    ridge: object = None
    gbm: lgb.LGBMRegressor | None = None
    features: list[str] = field(default_factory=list)
    dnf_rate: float = 0.12

    def __post_init__(self):
        if self.mode not in ("post_quali", "pre_quali"):
            raise ValueError("mode must be 'post_quali' or 'pre_quali'")
        self.features = list(POST_QUALI if self.mode == "post_quali" else PRE_QUALI)

    # ------------------------------------------------------------------ fitting
    def _fit_models(self, df: pd.DataFrame):
        X, y = df[self.features], df["order"].astype(float)
        w = _sample_weights(df, int(df["season"].max()))
        ridge = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                            keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        ridge.fit(X, y, ridge__sample_weight=w)
        gbm = lgb.LGBMRegressor(**GBM_PARAMS, random_state=self.seed,
                                monotone_constraints=[1 if c in MONOTONE_UP else 0 for c in self.features])
        gbm.fit(X, y, sample_weight=w)
        return ridge, gbm

    def _raw_scores(self, df: pd.DataFrame, ridge, gbm) -> np.ndarray:
        X = df[self.features]
        rid = df["raceId"].to_numpy()
        return (_zscore_by_race(-ridge.predict(X), rid)
                + _zscore_by_race(-gbm.predict(X), rid)
                + PRIOR_WEIGHT * _zscore_by_race(prior_strength(df, self.mode), rid))

    def fit(self, df: pd.DataFrame) -> "RacePredictor":
        df = df.dropna(subset=["order"]).sort_values(["date", "raceId"])
        races = df["raceId"].drop_duplicates().to_numpy()
        if len(races) > CALIB_RACES * 3:
            cut = set(races[-CALIB_RACES:])
            tr, ho = df[~df["raceId"].isin(cut)], df[df["raceId"].isin(cut)]
            r, g = self._fit_models(tr)
            ho_scores = self._raw_scores(ho, r, g)
            self.beta = fit_temperature(ho_scores, ho, top_k=5)
            self.beta_win = fit_temperature(ho_scores, ho, top_k=1)
        self.ridge, self.gbm = self._fit_models(df)
        recent = df[df["season"] >= df["season"].max() - 2]
        self.dnf_rate = float(1 - _finished(recent).mean())
        return self

    # --------------------------------------------------------------- inference
    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self._raw_scores(df, self.ridge, self.gbm)

    def predict(self, df: pd.DataFrame, n_sims: int = 20000) -> pd.DataFrame:
        """Predicted order and probabilities for every race in `df`."""
        out = []
        for _, g in df.groupby("raceId", sort=False):
            g = g.reset_index(drop=True)
            g["score"] = self.score(g)
            p_dnf = dnf_probability(g, self.dnf_rate)
            probs = simulate(g["score"].to_numpy() * self.beta, p_dnf, n_sims=n_sims, seed=self.seed)
            sharp = simulate(g["score"].to_numpy() * self.beta_win, p_dnf, n_sims=n_sims, seed=self.seed)
            probs["p_win"] = sharp["p_win"]
            # keep the probabilities coherent: P(win) <= P(podium) <= P(points)
            probs["p_podium"] = np.maximum(probs["p_podium"], probs["p_win"])
            probs["p_points"] = np.maximum(probs["p_points"], probs["p_podium"])
            g = pd.concat([g, probs], axis=1).sort_values("score", ascending=False)
            g["pred_order"] = np.arange(1, len(g) + 1)
            out.append(g)
        return pd.concat(out, ignore_index=True)

    def feature_importance(self) -> pd.Series:
        imp = pd.Series(self.gbm.booster_.feature_importance("gain"), index=self.features)
        return (imp / imp.sum()).sort_values(ascending=False)


# ----------------------------------------------------------- Plackett-Luce
#
# A race is simulated in two steps: each driver first retires with a small
# probability (crashes and failures are close to random and hit the front
# runners too), then the survivors are ordered by Plackett-Luce on their
# strengths. Fitting the temperature only on classified finishers keeps the
# order sharp at the front while the retirement step keeps points/podium
# probabilities honest.

def _finished(df: pd.DataFrame) -> np.ndarray:
    return df["position"].notna().to_numpy() if "position" in df else np.ones(len(df), bool)


def fit_temperature(scores: np.ndarray, df: pd.DataFrame, top_k: int = 5) -> float:
    """Maximum-likelihood PL temperature from the top-k classified finishers."""
    df = df.reset_index(drop=True)
    rid = df["raceId"].to_numpy()
    order = df["order"].to_numpy()
    fin = _finished(df)
    groups = []
    for r in np.unique(rid):
        m = (rid == r) & fin
        s, o = scores[m], order[m]
        groups.append((s, np.argsort(o)))

    def nll(beta):
        total = 0.0
        for s, idx in groups:
            sb = s * beta
            remaining = np.ones(len(sb), bool)
            for k in range(min(top_k, len(idx))):
                srem = sb[remaining]
                mx = srem.max()
                total -= sb[idx[k]] - (mx + np.log(np.exp(srem - mx).sum()))
                remaining[idx[k]] = False
        return total

    res = minimize_scalar(nll, bounds=(0.05, 10), method="bounded")
    return float(res.x)


def dnf_probability(df: pd.DataFrame, base_rate: float) -> np.ndarray:
    """Per-driver retirement probability: base rate nudged by the circuit's
    history and the team's recent reliability."""
    circ = df["circuit_dnf_rate"].fillna(base_rate).to_numpy()
    team = df["c_dnf_l"].fillna(base_rate / 2).to_numpy()   # mechanical only
    p = 0.5 * base_rate + 0.3 * circ + 0.2 * (team + base_rate / 2)
    return np.clip(p, 0.02, 0.4)


def simulate(strength: np.ndarray, p_dnf: np.ndarray | None = None,
             n_sims: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Monte-Carlo race outcomes (Gumbel-max trick for Plackett-Luce)."""
    rng = np.random.default_rng(seed)
    n = len(strength)
    key = strength[None, :] + rng.gumbel(size=(n_sims, n))
    if p_dnf is not None:
        out = rng.random((n_sims, n)) < p_dnf[None, :]
        key = np.where(out, key - 1e6, key)     # retirements go to the back
    order = np.argsort(-key, axis=1)
    pos = np.empty_like(order)
    pos[np.arange(n_sims)[:, None], order] = np.arange(1, n + 1)[None, :]
    return pd.DataFrame({
        "p_win": (pos == 1).mean(0),
        "p_podium": (pos <= 3).mean(0),
        "p_points": (pos <= 10).mean(0),
        "exp_pos": pos.mean(0),
    })
