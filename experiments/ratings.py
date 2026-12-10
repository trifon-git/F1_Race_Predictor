"""Dynamic skill ratings borrowed from other fields, computed online.

Every rating is read *before* a race (for that race's features) and updated
*after* it, in date order, so a row never sees its own result.

  * Elo (chess): pairwise multi-player Elo on the finishing order.
  * Weng-Lin Plackett-Luce rating (the open alternative to Microsoft's
    TrueSkill, used in online gaming): Bayesian mean + uncertainty per driver
    *and* per car, where a car's performance is driver skill + car skill.
    Variance grows between races (Glicko-style dynamics) and car variance is
    inflated at regulation resets.
  * Kalman filter (tracking / state-space): latent driver skill and car pace
    follow random walks; each qualifying session observes driver + car gap to
    the field, so team-mates separate driver from car and different teams
    separate the cars. The same filter is also run on race finishing order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from f1predictor import config

# rebrands of the same team: car ratings carry over through a rename
LINEAGE = {
    "toro-rosso": "rb-junior", "alphatauri": "rb-junior", "rb": "rb-junior", "racing-bulls": "rb-junior",
    "force-india": "silverstone", "racing-point": "silverstone", "aston-martin": "silverstone",
    "sauber": "hinwil", "alfa-romeo": "hinwil", "kick-sauber": "hinwil", "audi": "hinwil",
    "lotus-f1": "enstone", "renault": "enstone", "alpine": "enstone",
    "marussia": "manor", "manor": "manor",
}

RATING_FEATURES = [
    "elo_d", "elo_c",
    "wl_mu", "wl_d", "wl_c", "wl_sigma",
    "kfq_tot", "kfq_d", "kfq_c", "kfq_sd",
    "kfr_tot", "kfr_d", "kfr_c", "kfr_sd",
]


def _car(cid: str) -> str:
    return LINEAGE.get(cid, cid)


class _Elo:
    def __init__(self, k=24.0):
        self.k, self.r = k, {}

    def get(self, key):
        return self.r.get(key, 1500.0)

    def update(self, keys_in_order):
        r = np.array([self.get(k) for k in keys_in_order])
        n = len(r)
        if n < 2:
            return
        exp = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))   # P(i beats j)
        actual = np.triu(np.ones((n, n)), 1)                      # i ahead of j for i<j
        np.fill_diagonal(exp, 0)
        score = actual.sum(1) - exp.sum(1)
        for k_, s in zip(keys_in_order, score):
            self.r[k_] = self.get(k_) + self.k * s / (n - 1)

    def shrink(self, keys, keep):
        for k_ in keys:
            self.r[k_] = 1500 + keep * (self.r[k_] - 1500)


class _WengLin:
    """Weng & Lin (2011) Plackett-Luce Bayesian rating with two-member 'teams'
    (driver + car)."""

    def __init__(self, beta=4.0, tau_d=0.3, tau_c=0.8, mu0=25.0, sigma0=8.0):
        self.beta, self.tau_d, self.tau_c = beta, tau_d, tau_c
        self.mu0, self.sigma0 = mu0, sigma0
        self.mu, self.var = {}, {}

    def _get(self, k):
        return self.mu.get(k, self.mu0), self.var.get(k, self.sigma0 ** 2)

    def read(self, d, c):
        md, vd = self._get(("d", d))
        mc, vc = self._get(("c", c))
        return md, mc, vd, vc

    def drift(self, keys):
        for k in keys:
            m, v = self._get(k)
            tau = self.tau_d if k[0] == "d" else self.tau_c
            self.mu[k], self.var[k] = m, v + tau ** 2

    def reset_cars(self, keep=0.4, add_sd=6.0):
        for k in list(self.mu):
            if k[0] == "c":
                self.mu[k] = self.mu0 + keep * (self.mu[k] - self.mu0)
                self.var[k] = self.var[k] + add_sd ** 2

    def update(self, pairs_in_order):
        """pairs_in_order: [(driver, car), ...] best first."""
        n = len(pairs_in_order)
        if n < 2:
            return
        keys = [(("d", d), ("c", c)) for d, c in pairs_in_order]
        self.drift({k for pair in keys for k in pair})
        mus = np.array([self._get(a)[0] + self._get(b)[0] for a, b in keys])
        vars_ = np.array([self._get(a)[1] + self._get(b)[1] for a, b in keys])
        c = np.sqrt(np.sum(vars_ + self.beta ** 2))
        e = np.exp((mus - mus.max()) / c)
        tail = np.cumsum(e[::-1])[::-1]               # S_q = sum over ranks >= q
        omega = np.zeros(n)
        delta = np.zeros(n)
        for i in range(n):
            p = e[i] / tail[: i + 1]                  # q = 0..i (ranks at or above i)
            omega[i] = vars_[i] / c * ((1.0) - p.sum())
            delta[i] = np.sqrt(vars_[i]) / c * vars_[i] / c ** 2 * np.sum(p * (1 - p))
        for i, (a, b) in enumerate(keys):
            for k in (a, b):
                m, v = self._get(k)
                share = v / vars_[i]
                self.mu[k] = m + share * omega[i]
                self.var[k] = v * max(1 - share * delta[i], 1e-4)


class _Kalman:
    """Joint Kalman filter over driver skills and car paces (lower = faster)."""

    def __init__(self, obs_sd, q_d, q_c, p0_d, p0_c, reset_sd, reset_keep=0.3):
        self.obs_var = obs_sd ** 2
        self.q_d, self.q_c = q_d ** 2, q_c ** 2
        self.p0_d, self.p0_c = p0_d ** 2, p0_c ** 2
        self.reset_var, self.reset_keep = reset_sd ** 2, reset_keep
        self.idx: dict = {}
        self.x = np.zeros(0)
        self.P = np.zeros((0, 0))
        self.kind: list[str] = []

    def _ensure(self, key):
        if key not in self.idx:
            self.idx[key] = len(self.x)
            self.kind.append(key[0])
            self.x = np.append(self.x, 0.0)
            P = np.zeros((len(self.x), len(self.x)))
            P[:-1, :-1] = self.P
            P[-1, -1] = self.p0_d if key[0] == "d" else self.p0_c
            self.P = P
        return self.idx[key]

    def read(self, d, c):
        i, j = self._ensure(("d", d)), self._ensure(("c", c))
        tot_var = self.P[i, i] + self.P[j, j] + 2 * self.P[i, j]
        return self.x[i], self.x[j], np.sqrt(max(tot_var, 0))

    def predict_step(self):
        q = np.array([self.q_d if k == "d" else self.q_c for k in self.kind])
        self.P[np.diag_indices_from(self.P)] += q

    def reset_cars(self):
        cars = np.array([k == "c" for k in self.kind])
        self.x[cars] *= self.reset_keep
        self.P[cars, :] *= np.sqrt(self.reset_keep)
        self.P[:, cars] *= np.sqrt(self.reset_keep)
        self.P[cars, cars] += self.reset_var

    def update(self, drivers, cars, y):
        """y: observed values (centred within the session)."""
        y = np.asarray(y, float)
        ok = ~np.isnan(y)
        if ok.sum() < 4:
            return
        ii = [self._ensure(("d", d)) for d in drivers]
        jj = [self._ensure(("c", c)) for c in cars]
        n = len(y)
        H = np.zeros((n, len(self.x)))
        for r, (i, j) in enumerate(zip(ii, jj)):
            H[r, i] += 1
            H[r, j] += 1
        H, y = H[ok], y[ok] - np.mean(y[ok])
        H = H - H.mean(0, keepdims=True)              # observation is relative to the field
        S = H @ self.P @ H.T + self.obs_var * np.eye(len(y))
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ (y - H @ self.x)
        self.P = self.P - K @ H @ self.P
        self.P = (self.P + self.P.T) / 2


def add_ratings(feats: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Append RATING_FEATURES to a feature table (one row per race and driver)."""
    p = {"elo_k": 40.0, "wl": {}, "kfq": dict(obs_sd=0.35, q_d=0.02, q_c=0.03, p0_d=0.3, p0_c=1.0,
                                             reset_sd=0.8),
         "kfr": dict(obs_sd=0.35, q_d=0.01, q_c=0.03, p0_d=0.15, p0_c=0.25, reset_sd=0.2)}
    p.update(params or {})
    elo_d, elo_c = _Elo(p["elo_k"]), _Elo(p["elo_k"])
    wl = _WengLin(**p["wl"])
    kfq, kfr = _Kalman(**p["kfq"]), _Kalman(**p["kfr"])

    df = feats.sort_values(["date", "raceId"]).copy()
    out = []
    season = None
    for rid, g in df.groupby(["date", "raceId"], sort=True):
        g = g.copy()
        s = int(g["season"].iloc[0])
        if s != season:
            if season is not None and s in config.REG_RESET_SEASONS:
                wl.reset_cars()
                kfq.reset_cars()
                kfr.reset_cars()
                elo_c.shrink(list(elo_c.r), 0.4)
            season = s
        cars = [_car(c) for c in g["constructorId"]]
        drivers = g["driverId"].tolist()
        kfq.predict_step()
        kfr.predict_step()
        feats_ = {k: [] for k in RATING_FEATURES}
        for d, c in zip(drivers, cars):
            feats_["elo_d"].append(elo_d.get(d))
            feats_["elo_c"].append(elo_c.get(c))
            md, mc, vd, vc = wl.read(d, c)
            feats_["wl_mu"].append(md + mc)
            feats_["wl_d"].append(md)
            feats_["wl_c"].append(mc)
            feats_["wl_sigma"].append(np.sqrt(vd + vc))
            for name, kf in (("kfq", kfq), ("kfr", kfr)):
                xd, xc, sd = kf.read(d, c)
                feats_[f"{name}_tot"].append(xd + xc)
                feats_[f"{name}_d"].append(xd)
                feats_[f"{name}_c"].append(xc)
                feats_[f"{name}_sd"].append(sd)
        for k, v in feats_.items():
            g[k] = v
        out.append(g)

        if g["order"].isna().all():
            continue
        r = g.sort_values("order")
        rc = [_car(c) for c in r["constructorId"]]
        elo_d.update(r["driverId"].tolist())
        # constructor Elo: the team's best car
        best = r.assign(car=rc).drop_duplicates("car")["car"].tolist()
        elo_c.update(best)
        fin = r[r["position"].notna()]
        wl.update(list(zip(fin["driverId"], [_car(c) for c in fin["constructorId"]])))
        kfq.update(g["driverId"], cars, g["q_gap"].clip(upper=4).to_numpy())
        kfr.update(fin["driverId"], [_car(c) for c in fin["constructorId"]], fin["finish_pct"].to_numpy())
    res = pd.concat(out)
    return res.loc[feats.index] if res.index.isin(feats.index).all() else res
