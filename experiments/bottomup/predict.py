"""Predict a race bottom-up from timing models, then compile the result by Monte Carlo.

For a target race (date t) only sessions strictly before t are used, plus the
target weekend's own practice and sprint laps and the qualifying gaps / grid.

  1. Pace state: a Kalman filter tracks every team's race pace and every
     driver's offset to his team (both random walks, bigger jumps between
     seasons and at regulation resets), observed through the lap-level race and
     sprint pace estimates of timing.py.
  2. Weekend update: a ridge regression, fitted on earlier races, combines the
     Kalman prior with this weekend's practice long runs, sprint pace and
     qualifying gap into a race-pace forecast and its uncertainty.
  3. Circuit model: tyre wear / compound offsets / pit loss / dirty-air cost
     from earlier races at the circuit, shrunk to the recent field-wide values.
  4. Learned overtaking: a logistic model of "car within 2 s is ahead one lap
     later" on expected pace advantage and gap, with a circuit offset.
  5. Race replay Monte Carlo: each simulation replays a real earlier race at
     the circuit for the safety-car/VSC pattern and the stop plans teams used,
     draws lap-1 gaps from the empirical start distribution, and runs the race
     lap by lap with per-driver lap noise, dirty air, pit stops and passes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from timing import DRY

ERA_RESET = {2022, 2026}


# ===================================================================== pace
class PaceFilter:
    """Team pace + driver-offset Kalman filter over race/sprint pace (% of lap)."""

    def __init__(self, q_team=0.05, q_drv=0.01, r_team=0.10, r_drv=0.12,
                 season_jump=0.3, reset_jump=1.0):
        self.q_team, self.q_drv, self.r_team, self.r_drv = q_team, q_drv, r_team, r_drv
        self.season_jump, self.reset_jump = season_jump, reset_jump
        self.team, self.drv = {}, {}          # id -> [mean, var]
        self.season = None

    def _new_season(self, season):
        jump = self.reset_jump if season in ERA_RESET else self.season_jump
        for v in self.team.values():
            v[1] += jump
            if season in ERA_RESET:
                v[0] *= 0.5
        for v in self.drv.values():
            v[1] += 0.05
        self.season = season

    def prior(self, season, team_of: dict) -> dict:
        if self.season != season:
            self._new_season(season)
        out = {}
        for d, c in team_of.items():
            tm, tv = self.team.get(c, [0.3, 1.0])
            dm, dv = self.drv.get(d, [0.15, 0.15])
            out[d] = (tm + dm, tv + dv + self.q_team + self.q_drv)
        return out

    def update(self, season, pace: dict, team_of: dict, weight: float = 1.0):
        if self.season != season:
            self._new_season(season)
        by_team = {}
        for d, p in pace.items():
            c = team_of.get(d)
            if c is not None and np.isfinite(p) and abs(p) < 5:
                by_team.setdefault(c, []).append((d, p))
        for c, lst in by_team.items():
            t = self.team.setdefault(c, [0.3, 1.0])
            t[1] += self.q_team
            # team observation: mean of its drivers minus their current offsets
            obs = np.mean([p - self.drv.get(d, [0.15, 0.15])[0] for d, p in lst])
            r = self.r_team / weight / len(lst)
            k = t[1] / (t[1] + r)
            t[0] += k * (obs - t[0]); t[1] *= (1 - k)
            for d, p in lst:
                v = self.drv.setdefault(d, [0.15, 0.15])
                v[1] += self.q_drv
                r = self.r_drv / weight
                k = v[1] / (v[1] + r)
                v[0] += k * ((p - t[0]) - v[0]); v[1] *= (1 - k)


def kalman_priors(A: dict, F: pd.DataFrame, **kw) -> pd.DataFrame:
    """Prior pace mean/var for every (race, driver) in F, using sessions dated before the race."""
    team_of = {r: dict(zip(g.driverId, g.constructorId)) for r, g in F.groupby("raceId")}
    races = F[["raceId", "date", "season"]].drop_duplicates().sort_values("date")
    sess = sorted(((a["date"], 0 if s == "Sprint" else 1, rid, s) for (rid, s), a in A.items()))
    pf = PaceFilter(**kw)
    rows, i = [], 0
    for rid, date, season in races.itertuples(index=False):
        while i < len(sess) and sess[i][0] < date:
            d0, _, r0, s0 = sess[i]
            a = A[(r0, s0)]
            if r0 in team_of:
                w = (0.5 if s0 == "Sprint" else 1.0) * (0.3 if a["wet"] else 1.0)
                pf.update(d0.year, a["pace"], team_of[r0], w)
            i += 1
        for d, (m, v) in pf.prior(season, team_of[rid]).items():
            rows.append((rid, d, m, v))
    return pd.DataFrame(rows, columns=["raceId", "driverId", "k_mean", "k_var"])


# =============================================================== circuit
def shrink(vals, prior, k=2.0):
    vals = pd.Series(vals, dtype=float).dropna()
    return float((vals.sum() + k * prior) / (len(vals) + k)) if len(vals) else float(prior)


def circuit_model(A: dict, cid: str, date, generic=()) -> dict:
    past = [a for (r, s), a in A.items() if s == "Race" and a["date"] < date
            and a["date"] >= date - pd.Timedelta(days=365 * 4) and not a["wet"]]
    at = [a for a in past if a["circuitId"] == cid]
    at_deg = [] if "deg" in generic else at
    at_pit = [] if "pit" in generic else at
    get = lambda lst, k, lo, hi: pd.Series([np.clip(a["coef"].get(k, np.nan), lo, hi) for a in lst], dtype=float)
    p = {}
    for c in DRY:
        p[f"deg_{c}"] = shrink(get(at_deg, f"deg_{c}", -0.03, 0.3), get(past, f"deg_{c}", -0.03, 0.3).median())
    p["off_SOFT"] = 0.0
    for c in ("MEDIUM", "HARD"):
        p[f"off_{c}"] = shrink(get(at_deg, f"off_{c}", -1, 3), get(past, f"off_{c}", -1, 3).median())
    p["fuel"] = shrink(get(at, "fuel", -0.15, 0.15), get(past, "fuel", -0.15, 0.15).median())
    p["air1"] = shrink(get(at, "air1", 0, 1.5), get(past, "air1", 0, 1.5).median())
    p["pit_loss"] = shrink([a["pit_loss"] for a in at_pit], np.nanmedian([a["pit_loss"] for a in past]))
    p["ref_lap"] = float(np.mean([a["ref_lap"] for a in at])) if at else np.nan
    p["noise_pct"] = shrink([np.median(list(a["noise"].values())) for a in at],
                            np.median([np.median(list(a["noise"].values())) for a in past]))
    p["n_hist"] = len(at)
    # replay library: earlier races here (any weather), else the last two years everywhere
    lib = [a for (r, s), a in A.items() if s == "Race" and a["date"] < date and a["circuitId"] == cid
           and a["date"] >= date - pd.Timedelta(days=365 * 6)]
    if len(lib) < 2:
        lib = lib + [a for a in past if a["date"] >= date - pd.Timedelta(days=365 * 2)]
    p["library"] = lib
    return p


# ============================================================ overtaking
class PassModel:
    def __init__(self, A, date):
        ev = []
        for (r, s), a in A.items():
            if s == "Race" and a["date"] < date and not a["wet"] and len(a["overtakes"]):
                ev.append(a["overtakes"].assign(circuitId=a["circuitId"], raceId=r, date=a["date"]))
        ev = pd.concat(ev, ignore_index=True)
        X = self._X(ev["adv"].to_numpy(), ev["gap"].to_numpy())
        self.lr = LogisticRegression(max_iter=500).fit(X, ev["passed"])
        base = self.lr.predict_proba(X)[:, 1]
        ev["base"] = base
        g = ev.groupby("circuitId").agg(o=("passed", "sum"), e=("base", "sum"))
        # circuit log-odds offset, shrunk: (obs + k) / (exp + k)
        self.circ = np.log((g["o"] + 20) / (g["e"] + 20)).to_dict()
        self.ev = ev
        self.date = date

    def skills(self, team_of: dict, days=730, k_team=40, k_drv=40):
        """Overtaking factors as log-odds offsets, from 'car within 2 s' situations in the last two years,
        on top of pace advantage, gap and circuit:
          attack  - car/driver behind gets past more often than its pace says
          defence - car/driver ahead is passed less often than its pace says (positive = hard to pass)
        Split into the car (team, per race) and the driver beyond his car; both shrunk toward 0."""
        ev = self.ev[self.ev["date"] >= self.date - pd.Timedelta(days=days)].copy()
        if ev.empty:
            return {}, {}, {}, {}
        lo = np.log(ev["base"] / (1 - ev["base"])) + ev["circuitId"].map(self.circ).fillna(0)
        tf = [team_of.get(r, {}).get(d) for r, d in zip(ev["raceId"], ev["f"])]
        tl = [team_of.get(r, {}).get(d) for r, d in zip(ev["raceId"], ev["l"])]
        ev["tf"], ev["tl"] = tf, tl
        sig = lambda z: 1 / (1 + np.exp(-z))
        def off(col, z, k, sign=1.0):
            p = sig(z)
            g = pd.DataFrame({"k": ev[col], "o": ev["passed"], "e": p}).dropna().groupby("k")[["o", "e"]].sum()
            return (sign * np.log((g["o"] + k * 0.05) / (g["e"] + k * 0.05))).to_dict()
        t_att = off("tf", lo, k_team)
        t_def = off("tl", lo, k_team, -1.0)
        z2 = lo + ev["tf"].map(t_att).fillna(0) - ev["tl"].map(t_def).fillna(0)
        d_att = off("f", z2, k_drv)
        d_def = off("l", z2, k_drv, -1.0)
        return t_att, t_def, d_att, d_def

    @staticmethod
    def _X(adv, gap):
        adv = np.asarray(adv, float); gap = np.asarray(gap, float)
        return np.c_[adv, np.clip(adv, 0, None), gap, adv * gap]

    def coefs(self, cid):
        return self.lr.coef_[0], float(self.lr.intercept_[0] + self.circ.get(cid, 0.0))


# =========================================================== start model
def start_model(A, date):
    """Lap-1 gap to the leader vs grid slot: linear fit + empirical residuals (past races)."""
    rows = []
    for (r, s), a in A.items():
        if s == "Race" and a["date"] < date and a["date"] >= date - pd.Timedelta(days=365 * 4) \
                and not a["wet"] and not a["red"]:
            for d, (slot, gap) in a["start"].items():
                rows.append((slot, gap / a["ref_lap"] * 100))
    t = np.array(rows)
    t = t[t[:, 1] < 30]                          # lap-1 crash / pit = DNF-like, handled elsewhere
    b = np.polyfit(t[:, 0], t[:, 1], 1)
    res = t[:, 1] - np.polyval(b, t[:, 0])
    return b, res


# ============================================================ long runs
def long_runs(LP, rid, cp, min_laps=5):
    p = LP[(LP["raceId"] == rid) & LP["session"].isin(["FP1", "FP2", "FP3"]) & LP["Compound"].isin(DRY)
           & ~LP["pit_in"] & ~LP["pit_out"] & LP["green"] & LP["LapTime"].notna()]
    if p.empty:
        return pd.Series(dtype=float)
    best = p.groupby(["session", "driverId"])["LapTime"].transform("min")
    p = p[(p["LapTime"] < best * 1.06) & (p["LapTime"] > best * 1.005)]
    p = p[p.groupby(["session", "driverId", "Stint"])["LapTime"].transform("size") >= min_laps]
    if p.empty:
        return pd.Series(dtype=float)
    corr = p["LapTime"] - p["Compound"].map(lambda c: cp[f"deg_{c}"]) * p["TyreLife"].fillna(5) \
        - p["Compound"].map(lambda c: cp[f"off_{c}"])
    sess = p.assign(c=corr).groupby(["session", "driverId"])["c"].median().rename("c").reset_index()
    sess["gap"] = sess.groupby("session")["c"].transform(lambda s: (s / s.median() - 1) * 100)
    sess = sess[sess.groupby("session")["driverId"].transform("size") >= 6]
    return sess.groupby("driverId")["gap"].mean().clip(-3, 3)


# ======================================================= pit loss by team
def pit_offsets(A: dict, F: pd.DataFrame, date, days=365, k=6.0) -> dict:
    """Each team's pit-stop time loss vs the race median (s), from its stops in the last year.
    Captures both stationary time and pit-lane speed/entry/exit; shrunk toward 0 with k stops."""
    team_of = {r: dict(zip(g.driverId, g.constructorId)) for r, g in F.groupby("raceId")}
    rows = []
    for (r, s), a in A.items():
        if s == "Race" and date - pd.Timedelta(days=days) <= a["date"] < date and len(a["stops"]):
            st = a["stops"]
            st = st[(st["loss"] - st["loss"].median()).abs() < 8]      # drop drive-throughs, penalties, SC chaos
            dev = st["loss"] - st["loss"].median()
            rows += [(team_of.get(r, {}).get(d), v) for d, v in zip(st["driverId"], dev)]
    t = pd.DataFrame(rows, columns=["team", "dev"]).dropna()
    g = t.groupby("team")["dev"].agg(["sum", "count"])
    return (g["sum"] / (g["count"] + k)).to_dict()


# ============================================================ simulation
def _plan_for(plan, n_laps):
    stops = sorted(int(round(f * n_laps)) for f in plan["stops"])
    stops = [s for s in stops if 1 < s < n_laps]
    comps = [c if c in DRY else "MEDIUM" for c in plan["compounds"]][: len(stops) + 1]
    while len(comps) < len(stops) + 1:
        comps.append("HARD")
    return stops, comps


def simulate(pace_pct, sd_pct, grid_slot, p_dnf, n_laps, cp, pm_coef, start, rng,
             n_sims=800, pass_scale=1.0, ref=90.0, noise_mult=1.0, record=False, pit_loss=None, start_mult=1.0, air_mult=1.0, sc_on=True, shared_plan=False, forced=False, att=None, dfn=None):
    """Returns finishing positions (S x n), plus optional per-sim traces."""
    S, n = n_sims, len(pace_pct)
    lib = cp["library"]
    w_air = cp["air1"] * air_mult
    pit_loss = np.broadcast_to(np.asarray(pit_loss if pit_loss is not None else cp["pit_loss"], float), (n,))[None, :]
    deg = np.array([cp["deg_SOFT"], cp["deg_MEDIUM"], cp["deg_HARD"]])
    off = np.array([0.0, cp["off_MEDIUM"], cp["off_HARD"]])
    cidx = {c: i for i, c in enumerate(DRY)}
    coef, icpt = pm_coef
    # per-sim draws
    pace = (pace_pct[None, :] + rng.normal(size=(S, n)) * sd_pct[None, :]) / 100 * ref
    lap_sd = cp["noise_pct"] / 100 * ref * noise_mult
    b, res = start
    T = (np.polyval(b, grid_slot)[None, :] + start_mult * rng.choice(res, size=(S, n))) / 100 * ref
    T = T - T.min(1, keepdims=True)
    dnf_lap = np.where(rng.random((S, n)) < p_dnf[None, :], rng.integers(1, n_laps + 1, (S, n)), n_laps + 10)
    # scenario replay: pick an earlier race per sim
    tmpl = np.arange(S) if forced else rng.integers(0, len(lib), S)
    sc = np.zeros((S, n_laps + 2), bool); vsc = np.zeros((S, n_laps + 2), bool)
    max_st = 4
    stop_at = np.full((S, n, max_st), 10 ** 6)
    comp_seq = np.zeros((S, n, max_st + 1), int)
    for k in range(S):
        a = lib[tmpl[k]]
        m = len(a["sc_laps"])
        idx = np.minimum((np.arange(1, n_laps + 1) / n_laps * m).astype(int), m - 1)
        sc[k, 1:n_laps + 1] = a["sc_laps"][idx]; vsc[k, 1:n_laps + 1] = a["vsc_laps"][idx]
        plans = a["plans"] or [{"stops": [0.5], "compounds": ["MEDIUM", "HARD"]}]
        pick = np.arange(n) if forced else rng.integers(0, len(plans), n)
        if shared_plan:
            pick[:] = pick[0]
        for j in range(n):
            st, cs = _plan_for(plans[pick[j]], n_laps)
            st = st[:max_st]
            if len(st):
                stop_at[k, j, :len(st)] = np.clip(np.array(st) + rng.integers(-2, 3, len(st)), 2, n_laps - 1)
            comp_seq[k, j, :len(cs[:max_st + 1])] = [cidx[c] for c in cs[:max_st + 1]]
    sc[:, 1] = False; vsc[:, 1] = False
    if not sc_on:
        sc[:] = False; vsc[:] = False              # lap 1 is handled by the start model
    stint = np.zeros((S, n), int); age = np.ones((S, n))
    ar = np.arange(S)
    prev_gap = np.full((S, n), 5.0)
    trace = []
    for lap in range(2, n_laps + 1):
        cur = comp_seq[ar[:, None], np.arange(n)[None, :], np.minimum(stint, max_st)]
        exp_lt = pace + off[cur] + deg[cur] * age + cp["fuel"] * lap
        lt = exp_lt + rng.normal(0, lap_sd, (S, n))
        s_sc, s_vsc = sc[:, lap], vsc[:, lap]
        # stop decisions: planned lap, pulled forward up to 5 laps for a cheap stop under SC/VSC
        nxt = stop_at[ar[:, None], np.arange(n)[None, :], np.minimum(stint, max_st - 1)]
        cheap = (s_sc | s_vsc)[:, None] & (nxt - lap <= 5) & (nxt - lap > 0)
        due = (nxt == lap) | cheap
        due &= stint < max_st
        loss = np.where(s_sc[:, None], 0.45, np.where(s_vsc[:, None], 0.65, 1.0)) * pit_loss
        lt = lt + due * loss
        stint = stint + due; age = np.where(due, 0, age + 1)
        lt = lt + (prev_gap < 1.0) * w_air
        dead = dnf_lap <= lap
        newT = T + lt
        order = np.argsort(T, axis=1)
        if s_sc.any():
            # field bunches behind the safety car, order kept; stops still cost the SC share
            o = order[s_sc]
            lead = newT[s_sc].min(1, keepdims=True)
            b2 = np.empty_like(o, dtype=float)
            rows = np.arange(o.shape[0])[:, None]
            b2[rows, o] = lead + np.arange(n)[None, :] * 0.8 + (due[s_sc] * loss[s_sc])[rows, o]
            newT[s_sc] = b2
        green = ~(s_sc | s_vsc)
        if s_vsc.any():
            newT[s_vsc] = T[s_vsc] + ref * 1.3 + (due * loss)[s_vsc]   # gaps frozen, stops cheaper
        # passing: walk the old order; a car that caught the one ahead passes with the learned probability
        for k in range(1, n):
            f, l = order[:, k], order[:, k - 1]
            tf, tl = newT[ar, f], newT[ar, l]
            caught = (tf < tl + 0.25) & green & ~dead[ar, f] & ~dead[ar, l] & ~due[ar, f] & ~due[ar, l]
            adv = exp_lt[ar, l] - exp_lt[ar, f]
            gap = np.clip(T[ar, f] - T[ar, l], 0, 2)
            z = icpt + (0 if att is None else att[f] - dfn[l]) + coef[0] * adv + coef[1] * np.clip(adv, 0, None) + coef[2] * gap + coef[3] * adv * gap
            p = np.clip(pass_scale / (1 + np.exp(-z)), 0, 0.98)
            ok = rng.random(S) < p
            held = caught & ~ok
            newT[ar, f] = np.where(held, tl + 0.25, np.where(caught & ok & (tf > tl - 0.2), tl - 0.2, tf))
        newT = np.where(dead, 1e9 - dnf_lap * 1e3, newT)
        o2 = np.argsort(newT, axis=1)
        srt = np.take_along_axis(newT, o2, 1)
        g2 = np.diff(srt, axis=1, prepend=srt[:, :1] - 99)
        prev_gap = np.empty_like(newT); prev_gap[ar[:, None], o2] = g2
        T = newT
        if record:
            trace.append((lap, stint.copy(), T.copy()))
    pos = np.argsort(np.argsort(T, axis=1), axis=1) + 1
    fin = dnf_lap > n_laps
    return (pos, fin, trace) if record else (pos, fin)
