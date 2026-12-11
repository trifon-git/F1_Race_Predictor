"""Bottom-up timing models built from every lap of every past race and sprint.

For each session (race or sprint) a lap-level decomposition is fitted:

    lap = base + fuel*lap_no + compound offset + compound wear*tyre_age
          + driver pace + dirty-air cost (if < 1 s / 1-2 s behind a car) + noise

From it we keep, per session:
  * each driver's clean race pace (% of the lap, vs field median) and lap-to-lap noise
  * circuit traits: wear and offset per compound, fuel effect, pit-lane loss,
    dirty-air cost, the real safety-car / VSC lap pattern, the stop plans used
  * start: each driver's time lost/gained on lap 1 relative to his grid slot
  * overtaking events: every pair of cars within 2 s at a lap end, whether the
    follower was ahead one lap later, and the expected pace difference

Nothing here looks at results of the race being predicted: callers filter the
per-session tables by date (see predict.py).
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

DRY = ("SOFT", "MEDIUM", "HARD")


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def load_laps(paths, races: pd.DataFrame, drivers: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    lp = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    lp = lp.merge(races[["raceId", "season", "round", "circuitId", "date"]].rename(
        columns={"season": "year"}), on=["year", "round"], how="inner")
    by_name = {_norm(n): d for d, n in zip(drivers["driverId"], drivers["driverName"])}
    lp["driverId"] = lp["FullName"].map(lambda n: by_name.get(_norm(n)))
    ent = results[["raceId", "driverId"]].copy()
    ent["sur"] = ent["driverId"].str.split("-").str[-1].map(_norm)
    key = dict(zip(zip(ent["raceId"], ent["sur"]), ent["driverId"]))
    miss = lp["driverId"].isna()
    if miss.any():
        sur = lp.loc[miss, "FullName"].astype(str).str.split().str[-1].map(_norm)
        lp.loc[miss, "driverId"] = [key.get((r, s)) for r, s in zip(lp.loc[miss, "raceId"], sur)]
    lp = lp.dropna(subset=["driverId"])
    lp["session"] = lp["session"].replace({"Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3"})
    lp["TrackStatus"] = lp["TrackStatus"].astype(str)
    lp["green"] = lp["TrackStatus"].str.fullmatch(r"1+") | lp["TrackStatus"].isin(["nan", "None", ""])
    lp["sc"] = lp["TrackStatus"].str.contains("4")
    lp["vsc"] = lp["TrackStatus"].str.contains("6|7") & ~lp["sc"]
    lp["red"] = lp["TrackStatus"].str.contains("5")
    lp["pit_in"] = pd.to_numeric(lp["PitInTime"], errors="coerce").notna()
    lp["pit_out"] = pd.to_numeric(lp["PitOutTime"], errors="coerce").notna()
    for c in ("TyreLife", "LapNumber", "Stint", "LapTime", "Position"):
        lp[c] = pd.to_numeric(lp[c], errors="coerce")
    return lp


# --------------------------------------------------------------- one session
def _elapsed(g: pd.DataFrame) -> pd.DataFrame:
    """Cumulative race time per driver and gap to the car ahead at each lap end."""
    g = g.sort_values(["driverId", "LapNumber"]).copy()
    g["T"] = g.groupby("driverId")["LapTime"].cumsum()
    # a missing lap time breaks the clock for that driver from then on
    bad = g["LapTime"].isna().groupby(g["driverId"]).cummax()
    g.loc[bad, "T"] = np.nan
    g = g.sort_values(["LapNumber", "T"])
    g["ahead"] = g.groupby("LapNumber")["driverId"].shift(1)
    g["gap_ahead"] = g["T"] - g.groupby("LapNumber")["T"].shift(1)
    g["rank_T"] = g.groupby("LapNumber")["T"].rank(method="first")
    return g


def analyse_session(g: pd.DataFrame, grid: dict | None) -> dict | None:
    """Decompose one race/sprint. `grid`: driverId -> grid slot (1 = pole)."""
    n_laps = int(g["LapNumber"].max() or 0)
    if n_laps < 10 or g["driverId"].nunique() < 10:
        return None
    g = _elapsed(g)
    prev_gap = g.sort_values(["driverId", "LapNumber"]).groupby("driverId")["gap_ahead"].shift(1)
    g["prev_gap"] = prev_gap.reindex(g.index)
    clean = g[g["green"] & ~g["pit_in"] & ~g["pit_out"] & (g["LapNumber"] > 1)
              & g["Compound"].isin(DRY) & g["LapTime"].notna()]
    if len(clean) < 150:
        return None
    med = clean.groupby("driverId")["LapTime"].transform("median")
    clean = clean[(clean["LapTime"] < med * 1.05)]
    ref = float(clean["LapTime"].median())
    comps = [c for c in DRY if (clean["Compound"] == c).sum() > 25]
    drivers = sorted(clean["driverId"].unique())
    X, cols = [pd.get_dummies(pd.Categorical(clean["driverId"], drivers)).astype(float).to_numpy()], []
    for c in comps[1:]:
        X.append((clean["Compound"] == c).to_numpy(float)[:, None]); cols.append(f"off_{c}")
    X.append(clean["LapNumber"].to_numpy(float)[:, None]); cols.append("fuel")
    for c in comps:
        X.append(((clean["Compound"] == c) * clean["TyreLife"].fillna(1)).to_numpy(float)[:, None]); cols.append(f"deg_{c}")
    pg = clean["prev_gap"]
    X.append(((pg < 1.0) & pg.notna()).to_numpy(float)[:, None]); cols.append("air1")
    X.append(((pg >= 1.0) & (pg < 2.0)).to_numpy(float)[:, None]); cols.append("air2")
    X = np.hstack(X)
    y = clean["LapTime"].to_numpy()
    w = np.ones(len(y))
    for _ in range(3):                                   # Huber-style reweighting
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = np.minimum(1.0, 1.5 * s / (np.abs(r) + 1e-9))
    nd = len(drivers)
    coef = dict(zip(cols, beta[nd:]))
    # driver pace (fuel-, tyre- and traffic-corrected), as % of the lap vs field median
    dpace = pd.Series(beta[:nd], index=drivers)
    pace = (dpace - dpace.median()) / ref * 100
    resid = pd.Series(r, index=clean.index)
    noise = resid.groupby(clean["driverId"]).apply(lambda v: 1.4826 * np.median(np.abs(v - v.median())))
    nclean = clean.groupby("driverId").size()

    # pit-lane loss: in-lap + out-lap minus two predicted green laps
    fitted_base = {d: dpace[d] for d in drivers}
    loss = []
    gi = g.sort_values(["driverId", "LapNumber"])
    for d, q in gi.groupby("driverId"):
        if d not in fitted_base:
            continue
        lt = q.set_index("LapNumber")
        for L in lt.index[lt["pit_in"]]:
            if L + 1 in lt.index and lt.loc[L, "green"] and lt.loc[L + 1, "green"] and L > 1:
                tt = lt.loc[L, "LapTime"] + lt.loc[L + 1, "LapTime"]
                base = 2 * (fitted_base[d] + coef.get("fuel", 0) * (L + 0.5))
                v = tt - base
                if 8 < v < 50:
                    loss.append((d, int(L), v))
    # strategy actually used: stop laps (fraction of distance) and compounds
    plans = []
    fin = g.groupby("driverId")["LapNumber"].max()
    for d, q in gi.groupby("driverId"):
        if fin.get(d, 0) < 0.9 * n_laps:
            continue
        stops = (q.loc[q["pit_in"], "LapNumber"] / n_laps).round(3).tolist()
        stints = q.groupby("Stint")["Compound"].first().tolist()
        plans.append({"driverId": d, "stops": [s for s in stops if s < 0.98], "compounds": stints})
    # neutralisation pattern: which laps were under SC / VSC / red flag
    lapflag = g.groupby("LapNumber").agg(sc=("sc", "any"), vsc=("vsc", "any"), red=("red", "any"))
    # start: lap-1 time behind the leader vs what the grid slot implies
    l1 = g[g["LapNumber"] == 1].dropna(subset=["T"])
    start = {}
    if grid and len(l1) > 10:
        l1 = l1.assign(slot=l1["driverId"].map(grid)).dropna(subset=["slot"])
        l1 = l1[l1["slot"] > 0]
        if len(l1) > 10:
            gap = l1["T"] - l1["T"].min()
            # remove the pace part: an average lap-1 gap of 0.35 s per slot is fitted below
            start = dict(zip(l1["driverId"], zip(l1["slot"].astype(int), gap.to_numpy())))
    # overtaking events (green laps, neither car pitting)
    gp = g.dropna(subset=["T"]).set_index(["LapNumber", "driverId"])
    tyre = gp["TyreLife"]; comp = gp["Compound"]
    ev = []
    nxt = g.dropna(subset=["T"]).set_index(["LapNumber", "driverId"])["rank_T"]
    pin = gp["pit_in"] | gp["pit_out"]
    green_lap = lapflag.index[~(lapflag["sc"] | lapflag["vsc"] | lapflag["red"])]
    green_lap = set(green_lap)
    for (L, f), row in gp[(gp["gap_ahead"] < 2.0) & gp["ahead"].notna()].iterrows():
        if L < 2 or (L + 1) not in green_lap or L >= n_laps:
            continue
        lead = row["ahead"]
        try:
            if pin.get((L + 1, f), True) or pin.get((L + 1, lead), True) or pin.get((L, f), True) or pin.get((L, lead), True):
                continue
            rf, rl = nxt[(L + 1, f)], nxt[(L + 1, lead)]
        except KeyError:
            continue
        if f not in dpace or lead not in dpace:
            continue
        def exp_lap(d):
            c = comp.get((L + 1, d)); a = tyre.get((L + 1, d), 1)
            return dpace[d] + coef.get(f"off_{c}", 0.0) + coef.get(f"deg_{c}", 0.0) * (a if a == a else 1)
        adv = exp_lap(lead) - exp_lap(f)                 # > 0: follower expected faster
        ev.append((L, f, lead, float(row["gap_ahead"]), float(adv), int(rf < rl)))
    return {
        "n_laps": n_laps, "ref_lap": ref, "coef": coef, "comps": comps,
        "pace": pace.to_dict(), "noise": (noise / ref * 100).to_dict(), "nclean": nclean.to_dict(),
        "pit_loss": float(np.median([v for _, _, v in loss])) if loss else np.nan,
        "stops": pd.DataFrame(loss, columns=["driverId", "lap", "loss"]), "plans": plans,
        "sc_laps": lapflag["sc"].to_numpy(), "vsc_laps": lapflag["vsc"].to_numpy(),
        "red": bool(lapflag["red"].any()), "start": start,
        "overtakes": pd.DataFrame(ev, columns=["lap", "f", "l", "gap", "adv", "passed"]),
        "wet": bool((g["Compound"].isin(["INTERMEDIATE", "WET"])).mean() > 0.1),
    }


def analyse_all(lp: pd.DataFrame, results: pd.DataFrame) -> dict:
    """Per (raceId, session in {Race, Sprint}) analysis. Grid for races from F1DB results."""
    grid_r = results.dropna(subset=["grid"]).groupby("raceId").apply(
        lambda q: dict(zip(q["driverId"], q["grid"]))).to_dict()
    out = {}
    for (rid, sess), g in lp[lp["session"].isin(["Race", "Sprint"])].groupby(["raceId", "session"]):
        try:
            a = analyse_session(g, grid_r.get(rid) if sess == "Race" else None)
        except Exception as e:  # pragma: no cover
            print("skip", rid, sess, e)
            a = None
        if a is not None:
            a["date"] = g["date"].iloc[0]; a["circuitId"] = g["circuitId"].iloc[0]
            out[(rid, sess)] = a
    return out
