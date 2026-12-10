"""Lap-by-lap race simulator built from timing data (FastF1 laps, kept in the private F1_lap_data repo).

Everything is estimated walk-forward: for a target race only earlier races and
the target weekend's practice sessions (plus qualifying/grid) are used.

  1. Track traits from earlier races at the circuit: pit-lane time loss, safety
     car rate, tyre degradation per compound (fuel-corrected), compound offsets.
  2. Degradation vs temperature: a pooled slope of degradation on track
     temperature, so a hot race wears tyres faster than the circuit average.
  3. Race pace per driver: practice long runs (fuel/tyre corrected) and the
     qualifying gap, combined by a regression fitted on earlier races, whose
     residual spread becomes each driver's race-day pace uncertainty.
  4. Monte Carlo: every sim draws race-day pace, start, lap noise, safety cars,
     retirements; drivers follow the fastest 1- or 2-stop plan for their tyres
     and can only pass when their lap is faster than the car ahead by more than
     the circuit's overtaking threshold.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

DRY = ("SOFT", "MEDIUM", "HARD")


# ----------------------------------------------------------------- loading
def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def load_laps(paths, races: pd.DataFrame, drivers: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    lp = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    lp = lp.merge(races[["raceId", "season", "round", "circuitId", "laps"]].rename(
        columns={"season": "year", "laps": "race_laps"}), on=["year", "round"], how="inner")
    by_name = {_norm(n): d for d, n in zip(drivers["driverId"], drivers["driverName"])}
    lp["driverId"] = lp["FullName"].map(lambda n: by_name.get(_norm(n)))
    # fall back on surname within the race entry list
    ent = results[["raceId", "driverId"]].copy()
    ent["sur"] = ent["driverId"].str.split("-").str[-1]
    miss = lp["driverId"].isna()
    if miss.any():
        sur = lp.loc[miss, "FullName"].astype(str).str.split().str[-1].map(_norm)
        key = dict(zip(zip(ent["raceId"], ent["sur"].map(_norm)), ent["driverId"]))
        lp.loc[miss, "driverId"] = [key.get((r, s)) for r, s in zip(lp.loc[miss, "raceId"], sur)]
    lp = lp.dropna(subset=["driverId", "LapTime"])
    lp["session"] = lp["session"].replace({"Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3"})
    for c in ("IsAccurate", "Deleted", "FreshTyre"):
        if c in lp:
            lp[c] = lp[c].astype(str).str.lower().eq("true")
    lp["TrackStatus"] = lp["TrackStatus"].astype(str)
    lp["green"] = lp["TrackStatus"].str.fullmatch(r"1+") | lp["TrackStatus"].eq("nan")
    lp["pit_lap"] = pd.to_numeric(lp["PitInTime"], errors="coerce").notna() | \
        pd.to_numeric(lp["PitOutTime"], errors="coerce").notna()
    for c in ("TyreLife", "LapNumber", "Stint"):
        lp[c] = pd.to_numeric(lp[c], errors="coerce")
    return lp


# ------------------------------------------------------------ race analysis
def race_stats(lp: pd.DataFrame) -> pd.DataFrame:
    """One row per past race: pit loss, safety-car laps, fuel effect, degradation and
    offsets per compound, and each driver's race pace (in % of the lap)."""
    out = []
    race = lp[lp["session"] == "Race"]
    for rid, g in race.groupby("raceId"):
        n_laps = g["LapNumber"].max()
        if not n_laps or n_laps < 20:
            continue
        clean = g[g["green"] & ~g["pit_lap"] & (g["LapNumber"] > 1) & g["Compound"].isin(DRY)]
        if len(clean) < 200:
            continue
        med = clean.groupby("driverId")["LapTime"].transform("median")
        clean = clean[clean["LapTime"] < med * 1.04]
        ref = clean["LapTime"].median()
        # laptime = driver + compound + fuel*lap + deg_compound*tyre_age
        d = clean
        X = [pd.get_dummies(d["driverId"]).astype(float).to_numpy()]
        comps = [c for c in DRY if (d["Compound"] == c).sum() > 30]
        cols = []
        for c in comps[1:]:
            X.append((d["Compound"] == c).astype(float).to_numpy()[:, None]); cols.append(f"off_{c}")
        X.append(d["LapNumber"].to_numpy()[:, None]); cols.append("fuel")
        for c in comps:
            X.append(((d["Compound"] == c) * d["TyreLife"].fillna(0)).to_numpy()[:, None]); cols.append(f"deg_{c}")
        X = np.hstack(X)
        beta, *_ = np.linalg.lstsq(X, d["LapTime"].to_numpy(), rcond=None)
        nd = X.shape[1] - len(cols)
        coef = dict(zip(cols, beta[nd:]))
        # pit loss: in-lap + out-lap vs the driver's typical green lap
        dmed = clean.groupby("driverId")["LapTime"].median()
        pits = g[g["pit_lap"] & g["green"] & (g["LapNumber"] > 1)]
        loss = (pits.groupby(["driverId", "Stint"])["LapTime"].sum() - 2 * pits.groupby(["driverId", "Stint"])["driverId"].first().map(dmed))
        loss = loss[(loss > 10) & (loss < 45)]
        sc = g.groupby("LapNumber")["TrackStatus"].first().astype(str)
        sc_laps = sc.str.contains("4").sum()
        sc_starts = (sc.str.contains("4") & ~sc.shift(1, fill_value="1").str.contains("4")).sum()
        # each driver's extra wear: slope of the residual lap time on tyre age within stints
        resid = d["LapTime"].to_numpy() - X @ beta
        tl = d["TyreLife"].fillna(0)
        x = tl - tl.groupby([d["driverId"], d["Stint"]]).transform("mean")
        rr = pd.Series(resid, index=d.index)
        rr = rr - rr.groupby([d["driverId"], d["Stint"]]).transform("mean")
        num = (x * rr).groupby(d["driverId"]).sum()
        den = (x * x).groupby(d["driverId"]).sum()
        ddeg = (num / (den + 200)).clip(-0.1, 0.1)       # shrunk toward zero
        pace = clean.assign(c=clean["LapTime"] - coef.get("fuel", 0) * clean["LapNumber"])
        dp = pace.groupby("driverId")["c"].median()
        row = {"raceId": rid, "circuitId": g["circuitId"].iloc[0], "year": g["year"].iloc[0],
               "ref_lap": ref, "n_laps": n_laps, "pit_loss": loss.median() if len(loss) else np.nan,
               "sc_starts": sc_starts, "sc_laps": sc_laps, **coef,
               "pace": ((dp / dp.median() - 1) * 100).to_dict(), "ddeg": ddeg.to_dict()}
        out.append(row)
    return pd.DataFrame(out)


def long_runs(lp: pd.DataFrame, rid, deg: dict, min_laps: int = 5) -> pd.Series:
    """Practice long-run pace per driver for race `rid`, in % vs the field median,
    corrected for tyre age and compound with the given degradation estimates."""
    p = lp[(lp["raceId"] == rid) & lp["session"].isin(["FP1", "FP2", "FP3"]) & lp["Compound"].isin(DRY)
           & ~lp["pit_lap"] & lp["green"]]
    if p.empty:
        return pd.Series(dtype=float)
    best = p.groupby(["session", "driverId"])["LapTime"].transform("min")
    p = p[(p["LapTime"] < best * 1.06) & (p["LapTime"] > best * 1.005)]   # not push laps
    p = p[p.groupby(["session", "driverId", "Stint"])["LapTime"].transform("size") >= min_laps]
    if p.empty:
        return pd.Series(dtype=float)
    corr = p["LapTime"] - p["Compound"].map(lambda c: deg.get(f"deg_{c}", 0.05)) * p["TyreLife"].fillna(5) \
        - p["Compound"].map(lambda c: deg.get(f"off_{c}", 0.0))
    p = p.assign(c=corr)
    # compare within session (fuel programmes differ between sessions)
    sess = p.groupby(["session", "driverId"])["c"].median().rename("c").reset_index()
    sess["gap"] = sess.groupby("session")["c"].transform(lambda s: (s / s.median() - 1) * 100)
    n = sess.groupby("session")["driverId"].transform("size")
    sess = sess[n >= 6]
    return sess.groupby("driverId")["gap"].mean().clip(-3, 3)


# ---------------------------------------------------------------- the model
@dataclass
class SimParams:
    sigma_lap: float = 0.35       # s, lap-to-lap noise
    sigma_start: float = 0.8      # s, start/lap-1 noise
    pass_scale: float = 1.0       # multiplies the circuit overtaking threshold
    base_threshold: float = 0.6   # s/lap needed to pass on an average circuit
    temp_coef: float = 0.0        # fractional deg change per degree C above circuit mean
    n_sims: int = 1000


def _plan(n_laps, deg, off, pit_loss):
    """Fastest 1- or 2-stop plan for given per-compound deg (s/lap/lap) and offsets.
    Returns (stop_laps list, compounds list)."""
    best = (np.inf, None)
    comps = [c for c in DRY if c in deg]
    L = n_laps
    def stint(c, n):
        return n * off.get(c, 0) + deg[c] * n * (n - 1) / 2
    for a in comps:
        for b in comps:
            if a == b:
                continue
            for k in range(8, L - 7):
                t = stint(a, k) + stint(b, L - k) + pit_loss
                if t < best[0]:
                    best = (t, ([k], [a, b]))
    for a in comps:
        for b in comps:
            for c in comps:
                if len({a, b, c}) < 2:
                    continue
                for k1 in range(6, L - 12, 2):
                    for k2 in range(k1 + 6, L - 5, 2):
                        t = stint(a, k1) + stint(b, k2 - k1) + stint(c, L - k2) + 2 * pit_loss
                        if t < best[0]:
                            best = (t, ([k1, k2], [a, b, c]))
    return best[1]


def simulate_race(pace_s, sd_s, grid, p_dnf, n_laps, deg, off, pit_loss, sc_rate, threshold,
                  prm: SimParams, seed=0, deg_delta=None):
    """pace_s: expected race pace (s/lap, relative). Returns finishing positions (S x n)."""
    rng = np.random.default_rng(seed)
    S, n = prm.n_sims, len(pace_s)
    day = pace_s[None, :] + rng.normal(0, 1, (S, n)) * sd_s[None, :]
    stops, comps = _plan(n_laps, deg, off, pit_loss)
    # each driver's stop laps jitter by a few laps
    jit = rng.integers(-3, 4, (S, n, len(stops)))
    stop_lap = np.clip(np.array(stops)[None, None, :] + jit, 2, n_laps - 2)
    comp_deg = np.array([deg[c] for c in comps])
    comp_off = np.array([off.get(c, 0.0) for c in comps])
    stint = np.zeros((S, n), int)
    age = np.zeros((S, n))
    T = (np.argsort(np.argsort(grid)) * 0.25)[None, :] + rng.normal(0, prm.sigma_start, (S, n))
    dnf_lap = np.where(rng.random((S, n)) < p_dnf[None, :], rng.integers(1, n_laps + 1, (S, n)), n_laps + 10)
    sc_left = np.zeros(S, int)
    ar = np.arange(S)
    for lap in range(1, n_laps + 1):
        # safety car
        start_sc = (sc_left == 0) & (rng.random(S) < sc_rate) & (lap > 1) & (lap < n_laps - 2)
        sc_left = np.where(start_sc, rng.integers(3, 6, S), sc_left)
        under_sc = sc_left > 0
        extra = 0 if deg_delta is None else deg_delta[None, :] * age
        lt = day + comp_off[stint] + comp_deg[stint] * age + extra + rng.normal(0, prm.sigma_lap, (S, n))
        # pit stops (cheaper under the safety car; pull a stop forward if it is due soon)
        due = np.zeros((S, n), bool)
        for k in range(len(stops)):
            sl = stop_lap[:, :, k]
            early = under_sc[:, None] & (stint == k) & (sl - lap <= 6) & (sl - lap > 0)
            stop_lap[:, :, k] = np.where(early, lap, sl)
            due |= (stint == k) & (stop_lap[:, :, k] == lap)
        lt = lt + due * np.where(under_sc[:, None], pit_loss * 0.5, pit_loss)
        stint = stint + due
        age = np.where(due, 0, age + 1)
        prevT = T
        newT = T + lt
        dead = dnf_lap <= lap
        newT = np.where(dead, 1e9 + dnf_lap * 1e3 - lap, newT)
        if under_sc.any():
            # field bunches up behind the safety car, order kept
            order = np.argsort(prevT[under_sc], axis=1)
            lead = newT[under_sc].min(1, keepdims=True)
            bunched = np.empty_like(order, dtype=float)
            bunched[np.arange(order.shape[0])[:, None], order] = lead + np.arange(n)[None, :] * 0.6 \
                + due[under_sc][np.arange(order.shape[0])[:, None], order] * pit_loss * 0.5
            newT[under_sc] = np.where(dead[under_sc], newT[under_sc], bunched)
            sc_left = np.maximum(sc_left - 1, 0)
        # overtaking: walk the previous order; a follower that caught the car ahead only
        # gets by if it was quicker on this lap by more than the threshold
        order = np.argsort(prevT, axis=1)
        green = ~under_sc
        for k in range(1, n):
            f, l = order[:, k], order[:, k - 1]
            tf, tl = newT[ar, f], newT[ar, l]
            adv = (newT[ar, l] - prevT[ar, l]) - (newT[ar, f] - prevT[ar, f])
            caught = (tf < tl + 0.3) & green & ~dead[ar, f] & ~dead[ar, l]
            passes = adv > threshold * prm.pass_scale
            stuck = caught & ~passes
            newT[ar, f] = np.where(stuck, tl + 0.3, tf)
        T = newT
    return np.argsort(np.argsort(T, axis=1), axis=1) + 1
