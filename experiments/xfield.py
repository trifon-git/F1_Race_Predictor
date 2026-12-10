"""Cross-field model variants, all run through the same walk-forward backtest.

Each variant is a RacePredictor with one thing swapped:
  ratings   - Elo / Weng-Lin (TrueSkill-style) / Kalman driver+car ratings as extra features
  plrank    - Ridge replaced by a rank-ordered logit (Plackett-Luce choice model, econometrics)
  lambdamart- LightGBM regressor replaced by a LambdaMART ranker (web search)
  stack     - component weights learned on held-out races (forecast ensembling, meteorology)
  hazard    - DNF probability from a discrete-time hazard model (survival analysis)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1predictor import model as M
from f1predictor.model import (GBM_PARAMS, MONOTONE_UP, PRIOR_WEIGHT, RIDGE_ALPHA, CALIB_RACES,
                               RacePredictor, _finished, _sample_weights, _zscore_by_race,
                               dnf_probability, fit_temperature, prior_strength, simulate)
from ratings import RATING_FEATURES

HAZARD_FEATURES = ["c_dnf_l", "d_dnf_l", "circuit_dnf_rate", "street", "laps", "wet", "grid_pct",
                   "q_pct", "reg_reset", "races_since_reset", "season_frac", "d_starts", "n_entries"]


# ------------------------------------------------------------- rank-ordered logit
class PLRank:
    """Linear Plackett-Luce (exploded / rank-ordered logit) fitted by penalised MLE."""

    def __init__(self, l2=1.0):
        self.l2 = l2
        self.prep = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                                keep_empty_features=True), StandardScaler())

    def fit(self, X, df, w):
        Z = self.prep.fit_transform(X)
        fin = _finished(df)
        rid, order = df["raceId"].to_numpy(), df["order"].to_numpy()
        groups = []
        for r in np.unique(rid):
            idx = np.where((rid == r) & fin)[0]
            idx = idx[np.argsort(order[idx])]
            groups.append(idx)
        N = max(len(g) for g in groups)
        F = Z.shape[1]
        Xg = np.zeros((len(groups), N, F))
        mask = np.zeros((len(groups), N), bool)
        wg = np.zeros(len(groups))
        for k, idx in enumerate(groups):
            Xg[k, :len(idx)] = Z[idx]
            mask[k, :len(idx)] = True
            wg[k] = w[idx[0]]
        tri = np.triu(np.ones((N, N), bool))           # j >= k
        wsum = wg.sum()

        def f(beta):
            u = Xg @ beta
            u = np.where(mask, u, -np.inf)
            # A[k, j] = u_j for j >= k
            A = np.where(tri[None] & mask[:, None, :], u[:, None, :], -np.inf)
            mx = A.max(-1, keepdims=True)
            mx = np.where(np.isfinite(mx), mx, 0)
            ex = np.exp(A - mx)
            den = ex.sum(-1, keepdims=True)
            lse = (np.log(np.where(den > 0, den, 1)) + mx)[..., 0]
            ll = np.where(mask, np.where(mask, u, 0) - lse, 0).sum(1)
            P = ex / np.where(den > 0, den, 1)
            P = P * mask[:, :, None]
            coef = P.sum(1) - mask                       # sum_k P[k, j] - 1
            grad = np.einsum("r,rj,rjf->f", wg, coef, Xg)
            nll = -(wg * ll).sum() / wsum + self.l2 * beta @ beta / 2
            return nll, grad / wsum + self.l2 * beta
        res = minimize(f, np.zeros(F), jac=True, method="L-BFGS-B", options={"maxiter": 300})
        self.beta = res.x
        return self

    def predict(self, X):
        return self.prep.transform(X) @ self.beta     # higher = better


# ----------------------------------------------------------------- the model
@dataclass
class XPredictor(RacePredictor):
    extra: list = field(default_factory=list)
    linear: str = "ridge"           # ridge | plrank
    tree: str = "gbm"               # gbm | lambdamart
    stack: bool = False
    hazard: bool = False
    weights: np.ndarray | None = None

    def __post_init__(self):
        super().__post_init__()
        self.features = self.features + list(self.extra)

    def _fit_models(self, df):
        X = df[self.features]
        w = _sample_weights(df, int(df["season"].max()))
        if self.linear == "ridge":
            lin = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
            lin.fit(X, df["order"].astype(float), ridge__sample_weight=w)
        else:
            lin = PLRank().fit(X, df, w)
        if self.tree == "gbm":
            tree = lgb.LGBMRegressor(**GBM_PARAMS, random_state=self.seed,
                                     monotone_constraints=[1 if c in MONOTONE_UP else 0 for c in self.features])
            tree.fit(X, df["order"].astype(float), sample_weight=w)
        else:
            d = df.sort_values(["date", "raceId"])
            n = d.groupby("raceId", sort=False)["order"].transform("max")
            rel = (n + 1 - d["order"]).clip(lower=0).astype(int)   # winner gets the highest label
            params = {k: v for k, v in GBM_PARAMS.items() if k not in ("objective", "alpha")}
            tree = lgb.LGBMRanker(**params, objective="lambdarank", random_state=self.seed,
                                  label_gain=list(range(0, 40)), lambdarank_truncation_level=10,
                                  monotone_constraints=[-1 if c in MONOTONE_UP else 0 for c in self.features])
            tree.fit(d[self.features], rel, group=d.groupby("raceId", sort=False).size().to_numpy(),
                     sample_weight=_sample_weights(d, int(d["season"].max())))
        return lin, tree

    def _components(self, df, lin, tree):
        X, rid = df[self.features], df["raceId"].to_numpy()
        zl = _zscore_by_race(-lin.predict(X) if self.linear == "ridge" else lin.predict(X), rid)
        zt = _zscore_by_race(-tree.predict(X) if self.tree == "gbm" else tree.predict(X), rid)
        zp = _zscore_by_race(prior_strength(df, self.mode), rid)
        return np.c_[zl, zt, zp]

    def _raw_scores(self, df, lin, tree):
        w = self.weights if self.weights is not None else np.array([1, 1, PRIOR_WEIGHT])
        return self._components(df, lin, tree) @ w

    def fit(self, df):
        df = df.dropna(subset=["order"]).sort_values(["date", "raceId"])
        races = df["raceId"].drop_duplicates().to_numpy()
        if len(races) > CALIB_RACES * 3:
            cut = set(races[-CALIB_RACES:])
            tr, ho = df[~df["raceId"].isin(cut)], df[df["raceId"].isin(cut)]
            lin, tree = self._fit_models(tr)
            if self.stack:
                C = self._components(ho, lin, tree)
                def nll(w):
                    return fit_nll(C @ w, ho)
                w0 = np.array([1, 1, PRIOR_WEIGHT])
                self.weights = minimize(nll, w0, method="Nelder-Mead", options={"maxiter": 300}).x
                # shrink toward the fixed blend: 25 races is a small sample
                self.weights = 0.5 * self.weights / max(self.weights.sum(), 1e-6) * w0.sum() + 0.5 * w0
            ho_scores = self._raw_scores(ho, lin, tree)
            self.beta = fit_temperature(ho_scores, ho, top_k=5)
            self.beta_win = fit_temperature(ho_scores, ho, top_k=1)
        self.ridge, self.gbm = self._fit_models(df)
        recent = df[df["season"] >= df["season"].max() - 2]
        self.dnf_rate = float(1 - _finished(recent).mean())
        if self.hazard:
            # discrete-time hazard: P(retire) = 1 - (1 - h)^laps, logit(h) linear in features
            X = df[HAZARD_FEATURES]
            y = (~_finished(df)).astype(int)
            w = _sample_weights(df, int(df["season"].max()))
            self.haz = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     LogisticRegression(C=0.3, max_iter=500))
            self.haz.fit(X, y, logisticregression__sample_weight=w)
        return self

    def score(self, df):
        return self._raw_scores(df, self.ridge, self.gbm)

    def predict(self, df, n_sims=20000):
        out = self._predict(df, n_sims)
        # simulated 80% interval for the finishing position (to compare with conformal)
        q = []
        for _, g in out.groupby("raceId", sort=False):
            rng = np.random.default_rng(self.seed)
            s = g["score"].to_numpy() * self.beta
            key = s[None, :] + rng.gumbel(size=(4000, len(s)))
            pdnf = np.clip(dnf_probability(g, self.dnf_rate), 0, 1)
            key = np.where(rng.random(key.shape) < pdnf[None, :], key - 1e6, key)
            pos = np.argsort(np.argsort(-key, 1), 1) + 1
            q.append(pd.DataFrame({"q10": np.percentile(pos, 10, 0), "q90": np.percentile(pos, 90, 0)}, index=g.index))
        return out.join(pd.concat(q))

    def _predict(self, df, n_sims):
        if not self.hazard:
            return super().predict(df, n_sims)
        orig = M.dnf_probability
        M_haz = self.haz
        try:
            M.dnf_probability = lambda g, base: np.clip(M_haz.predict_proba(g[HAZARD_FEATURES])[:, 1], 0.01, 0.6)
            # RacePredictor.predict looks the function up in its module globals
            import f1predictor.model as mm
            mm.dnf_probability = M.dnf_probability
            return super().predict(df, n_sims)
        finally:
            M.dnf_probability = orig


def fit_nll(s, df, top_k=5):
    df = df.reset_index(drop=True)
    total = 0.0
    fin = _finished(df)
    for _, idx in df.groupby("raceId").indices.items():
        idx = idx[fin[idx]]
        sc, od = s[idx], df["order"].to_numpy()[idx]
        srt = np.argsort(od)
        rem = np.ones(len(sc), bool)
        for k in range(min(top_k, len(sc))):
            m = sc[rem].max()
            total -= sc[srt[k]] - (m + np.log(np.exp(sc[rem] - m).sum()))
            rem[srt[k]] = False
    return total
