"""Race-engineer / strategist report for one race, built from the bottom-up timing simulator.

usage: python engineer.py SEASON ROUND [out.json]

Everything uses only data available before lights out (same rules as the backtest):
earlier races, this weekend's practice and sprint, qualifying and the grid.

Strategy is chosen by a randomised experiment inside the Monte Carlo: in every simulated
race each driver is given one of the candidate plans at random, so the average finishing
position of (driver, plan) measures what that plan is worth for that driver given his
pace, grid slot, traffic, pit crew and the circuit's safety-car history.
"""
from __future__ import annotations

import itertools, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import run_backtest as RB
from predict import DRY, simulate

OPENF1 = os.path.join(os.environ.get("F1_LAP_DATA", os.path.join(RB.ROOT, "..", "f1_lap_data")), "data", "openf1")
SHORT = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}


# ------------------------------------------------------------- tyre model
def stint_time(cp, comp, n, start_lap):
    """Time of an n-lap stint on new `comp` tyres starting at race lap start_lap (relative to a SOFT lap at 0 fuel)."""
    laps = np.arange(n)
    return float(np.sum(cp[f"off_{comp}"] + cp[f"deg_{comp}"] * (laps + 1) + cp["fuel"] * (start_lap + laps)))


def best_stops(cp, comps, n_laps, pit_loss, min_stint=6):
    """Optimal stop laps for a compound sequence (grid search). Returns (time, [stop laps])."""
    k = len(comps) - 1
    best = (np.inf, None)
    step = 1 if k == 1 else 2
    for stops in itertools.combinations(range(min_stint, n_laps - min_stint + 1, step), k):
        if any(b - a < min_stint for a, b in zip(stops, stops[1:])):
            continue
        edges = (0,) + stops + (n_laps,)
        t = sum(stint_time(cp, c, e1 - e0, e0) for c, e0, e1 in zip(comps, edges, edges[1:])) + k * pit_loss
        if t < best[0]:
            best = (t, list(stops))
    return best


def candidate_plans(cp, n_laps, pit_loss, max_plans=6, window=25.0):
    plans = []
    for k in (1, 2, 3):
        for comps in itertools.product(DRY, repeat=k + 1):
            if len(set(comps)) < 2:           # dry rules: two different compounds
                continue
            if k == 3 and len(set(comps)) < 3 and comps.count("SOFT") < 2:
                continue
            t, stops = best_stops(cp, list(comps), n_laps, pit_loss)
            if stops is not None:
                plans.append({"comps": list(comps), "stops": stops, "time": t})
    plans.sort(key=lambda p: p["time"])
    best = plans[0]["time"]
    keep = [p for p in plans if p["time"] - best <= window][:max_plans]
    for p in keep:
        p["delta"] = p["time"] - best
        p["name"] = "-".join(SHORT[c] for c in p["comps"]) + f" ({len(p['stops'])}-stop)"
    return keep


def plan_frac(p, n_laps):
    return {"stops": [s / n_laps for s in p["stops"]], "compounds": p["comps"]}


# --------------------------------------------------------- pit crew data
NUM = pd.read_parquet(RB.ROOT + "/data/cache/laps_mapped.parquet", columns=["DriverNumber", "driverId", "year"]).drop_duplicates()


def driver_pit_times(date):
    """OpenF1 (2023+) per driver over the last year of races: pit-lane time vs that race's median
    (pit-lane speed, entry/exit lines and the stop itself) and the stationary time where reported."""
    fs = sorted(f for f in os.listdir(OPENF1) if f.endswith("_pit.parquet")) if os.path.isdir(OPENF1) else []
    if not fs:
        return pd.DataFrame()
    p = pd.concat([pd.read_parquet(os.path.join(OPENF1, f)) for f in fs], ignore_index=True)
    p = p[p["session_name"].eq("Race")].copy()
    p["t"] = pd.to_datetime(p["date"], utc=True, format="ISO8601").dt.tz_localize(None)
    p = p[(p["t"] < date) & (p["t"] >= date - pd.Timedelta(days=365))]
    p = p[(p["lane_duration"] > 10) & (p["lane_duration"] < 60)]
    if p.empty:
        return pd.DataFrame()
    p["rel"] = p["lane_duration"] - p.groupby("session_key")["lane_duration"].transform("median")
    p = p[p["rel"].abs() < 8]
    p["year"] = p["t"].dt.year
    num = NUM.assign(driver_number=pd.to_numeric(NUM["DriverNumber"], errors="coerce"))
    p = p.merge(num[["driver_number", "year", "driverId"]], on=["driver_number", "year"], how="inner")
    return p.groupby("driverId").agg(lane_rel=("rel", "median"), lane_stops=("rel", "size"),
                                     stationary=("stop_duration", "median"))


def warmup_penalty(cid, date):
    """First flying lap on new tyres minus the next three laps (s), earlier races at this circuit, shrunk to all."""
    lp = WARM[(WARM["date"] < date) & (WARM["date"] >= date - pd.Timedelta(days=365 * 4))]
    allv = lp["d"].median() if len(lp) else 0.1
    at = lp.loc[lp["circuitId"] == cid, "d"]
    return float((at.sum() + 30 * allv) / (len(at) + 30))


def _warm_table():
    lp = pd.read_parquet(RB.ROOT + "/data/cache/laps_mapped.parquet",
                         columns=["raceId", "date", "circuitId", "session", "driverId", "Stint", "Compound",
                                  "TyreLife", "FreshTyre", "LapTime", "green", "pit_in", "pit_out"])
    r = lp[(lp.session == "Race") & lp.green & lp.Compound.isin(DRY) & ~lp.pit_in & ~lp.pit_out & lp.LapTime.notna()]
    r = r[r.FreshTyre.astype(str).str.lower().eq("true")]
    key = ["raceId", "driverId", "Stint"]
    r = r.assign(first=r.groupby(key).TyreLife.transform("min"))
    a = r[r.TyreLife == r["first"]].set_index(key)[["LapTime", "date", "circuitId"]]
    b = r[(r.TyreLife > r["first"]) & (r.TyreLife <= r["first"] + 3)].groupby(key).LapTime.median()
    a["d"] = a["LapTime"] - b
    return a.dropna(subset=["d"]).query("d.abs() < 3").reset_index()


WARM = _warm_table()


# ------------------------------------------------------------------ report
def build(season: int, rnd: int, n_sims=3000, seed=0) -> dict:
    r = RB.RACES[(RB.RACES.season == season) & (RB.RACES["round"] == rnd)]
    rid = int(r.index[0]); r = r.iloc[0]
    g, (pos, fin, trace), cp, pm, x = RB.predict_race(rid, n_sims=n_sims, sd_mult=0.6, seed=seed, record=True)
    n_laps = RB.scheduled_laps(r)
    ref = cp["ref_lap"] if np.isfinite(cp["ref_lap"]) else 90.0
    names = RB.D.drivers.set_index("driverId")["driverName"]
    pit = cp["pit_loss"] + g["pit_offset"].to_numpy()

    # ---- strategy experiment: random candidate plan per driver per sim
    plans = candidate_plans(cp, n_laps, float(cp["pit_loss"]))
    rng = np.random.default_rng(seed + 1)
    S = n_sims
    assign = rng.integers(0, len(plans), (S, len(g)))
    lib_cp = dict(cp)
    lib_cp["library"] = [dict(a, plans=[]) for a in cp["library"]]     # SC replay only, plans forced below
    beta, sd = RB.pace_regression(r.date)
    pace = g["pace_pred"].to_numpy()
    slot = g["grid_pct"].fillna(1.0).rank(method="first").to_numpy()
    p_dnf = np.zeros(len(g))
    skw = dict(att=(g["ovt_att_car"] + g["ovt_att_drv"]).to_numpy(), dfn=(g["ovt_def_car"] + g["ovt_def_drv"]).to_numpy())
    pos_s, fin_s = _sim_forced(pace, np.full(len(g), sd * 0.6), slot, p_dnf, n_laps, lib_cp, pm.coefs(r.circuitId),
                               RB.start_model(RB.A, r.date), rng, plans, assign, ref, pit, **skw)
    exp = np.full((len(g), len(plans)), np.nan); se = np.full_like(exp, np.nan)
    for j in range(len(g)):
        for k in range(len(plans)):
            m = assign[:, j] == k
            if m.sum() > 20:
                exp[j, k] = pos_s[m, j].mean(); se[j, k] = pos_s[m, j].std() / np.sqrt(m.sum())

    # ---- central race with everyone on his best plan: traffic, gaps, undercut windows
    best_k = np.nanargmin(exp, axis=1)
    assign_best = np.tile(best_k, (600, 1))
    rng2 = np.random.default_rng(seed + 2)
    pos_c, _, tr = _sim_forced(pace, np.full(len(g), sd * 0.6), slot, p_dnf, n_laps, lib_cp, pm.coefs(r.circuitId),
                               RB.start_model(RB.A, r.date), rng2, plans, assign_best, ref, pit, record=True, **skw)
    Ts = np.stack([t for _, _, t in tr], 0)                     # laps x S x n
    srt = np.sort(Ts, axis=2)
    rank = np.argsort(np.argsort(Ts, axis=2), axis=2)
    ahead_T = np.take_along_axis(srt, np.maximum(rank - 1, 0), 2)
    gap_ahead = np.where(rank > 0, Ts - ahead_T, np.inf)
    dirty_laps = (gap_ahead < 1.0).sum(0).mean(0)
    warm = warmup_penalty(r.circuitId, r.date)

    order = np.argsort(g["exp_pos_fin"].to_numpy())
    pt = driver_pit_times(r.date)
    rank_hist = x["k_mean"].rank(method="first").to_numpy()
    rank_q = x["q_gap"].rank(method="first").to_numpy()
    rank_lr = x["lr"].where(x["lr_na"] == 0).rank(method="first").fillna(99).to_numpy()
    drivers = []
    for i in range(len(g)):
        row = g.iloc[i]; xi = x.iloc[i]
        k = int(best_k[i]); p = plans[k]
        alt = sorted([(exp[i, kk], kk) for kk in range(len(plans)) if np.isfinite(exp[i, kk]) and kk != k])[:2]
        # pace sources, all converted to s/lap
        to_s = lambda v: float(v) / 100 * ref
        src = {"history (Kalman)": to_s(xi["k_mean"]), "qualifying gap": to_s(xi["q_gap"]),
               "practice long runs": None if xi["lr_na"] else to_s(xi["lr"]),
               "sprint": None if xi["sp_na"] else to_s(xi["sp"])}
        vals = [v for v in src.values() if v is not None]
        flags = []
        if xi["lr_na"]:
            flags.append("no usable practice long run: race pace leans on history and quali")
        rk_h, rk_q = int(rank_hist[i]), int(rank_q[i])
        if abs(rk_h - rk_q) >= 5:
            flags.append(f"qualifying (P{rk_q}) and race-pace history (P{rk_h}) disagree: race pace is uncertain")
        if not xi["lr_na"] and abs(int(rank_lr[i]) - rk_q) >= 5:
            flags.append(f"practice long-run pace ranks P{int(rank_lr[i])} vs P{rk_q} in qualifying")
        if row["pit_offset"] > 0.4:
            flags.append(f"slow pit stops: +{row['pit_offset']:.1f} s per stop vs field")
        if dirty_laps[i] > 0.4 * n_laps:
            flags.append(f"expected {dirty_laps[i]:.0f} laps in dirty air (<1 s)")
        if alt and alt[0][0] - exp[i, k] < 2 * np.hypot(se[i, k], se[i, alt[0][1]]):
            flags.append(f"strategy is a coin flip: {p['name']} and {plans[alt[0][1]]['name']} are within simulation noise")
        q = np.percentile(pos[:, i], [10, 50, 90])
        drivers.append({
            "driverId": row.driverId, "driver": names.get(row.driverId, row.driverId), "team": row.constructorId,
            "grid": int(slot[i]), "pred": int(row.pred_order),
            "p_win": float(row.p_win), "p_podium": float(row.p_podium), "p_points": float(row.p_points),
            "pos_p10": float(q[0]), "pos_p50": float(q[1]), "pos_p90": float(q[2]),
            "pace_s": to_s(row.pace_pred), "pace_sd_s": to_s(sd * 0.6), "pace_sources_s": src,
            "pit_loss_s": float(pit[i]), "team_pit_offset_s": float(row["pit_offset"]),
            "pit_lane_vs_median_s": float(pt.loc[row.driverId, "lane_rel"]) if row.driverId in pt.index else None,
            "stationary_s": float(pt.loc[row.driverId, "stationary"]) if row.driverId in pt.index and pt.loc[row.driverId, "stationary"] == pt.loc[row.driverId, "stationary"] else None,
            "pit_stops_measured": int(pt.loc[row.driverId, "lane_stops"]) if row.driverId in pt.index else 0,
            "overtake_attack": {"car": float(row.get("ovt_att_car", 0)), "driver": float(row.get("ovt_att_drv", 0))},
            "overtake_defence": {"car": float(row.get("ovt_def_car", 0)), "driver": float(row.get("ovt_def_drv", 0))},
            "dirty_air_laps": float(dirty_laps[i]), "dirty_air_cost_s": float(dirty_laps[i] * cp["air1"]),
            "best_plan": {"name": p["name"], "stops": p["stops"], "compounds": p["comps"], "exp_pos": float(exp[i, k])},
            "alt_plans": [{"name": plans[kk]["name"], "exp_pos": float(v)} for v, kk in alt],
            "flags": flags,
        })
    # undercut / overcut between neighbours in the predicted order (central race, before the first stop)
    pairs = []
    for a, b in zip(order[:-1], order[1:]):
        pa, pb = plans[best_k[a]], plans[best_k[b]]
        L = min(pa["stops"][0], pb["stops"][0])
        lap_idx = max(L - 3, 0)
        same = (rank[lap_idx, :, b] == rank[lap_idx, :, a] + 1)
        gap = float(np.median((Ts[lap_idx, :, b] - Ts[lap_idx, :, a])[same])) if same.any() else np.nan
        ca, cnew = pa["comps"][0], pb["comps"][1]
        # follower b stops one lap earlier than leader a: new-tyre lap vs old-tyre lap, minus warm-up
        gain1 = cp[f"off_{ca}"] + cp[f"deg_{ca}"] * L - (cp[f"off_{cnew}"] + cp[f"deg_{cnew}"]) - warm
        gain3 = sum(cp[f"off_{ca}"] + cp[f"deg_{ca}"] * (L + i) - (cp[f"off_{cnew}"] + cp[f"deg_{cnew}"] * (i + 1))
                    for i in range(3)) - warm
        pit_diff = float(pit[a] - pit[b])
        need = gain1 + pit_diff            # largest gap the undercut can close in one pit cycle
        if gain1 < 0:
            verdict = "overcut better: old tyre still faster than a new one's first lap"
        elif np.isfinite(gap) and gap < need:
            verdict = "undercut on: one lap early is enough"
        elif np.isfinite(gap) and gap < gain3 + pit_diff:
            verdict = "undercut needs a stop ~3 laps early"
        else:
            verdict = "gap too big: stay on own plan"
        pairs.append({"attacker": names.get(g.driverId.iloc[b]), "target": names.get(g.driverId.iloc[a]),
                      "window_lap": int(L), "exp_gap_s": gap, "undercut_gain_1lap_s": float(gain1),
                      "undercut_gain_3lap_s": float(gain3), "pit_crew_diff_s": pit_diff,
                      "undercut_max_gap_s": float(need), "verdict": verdict})
    sc_share = float(np.mean([a["sc_laps"].any() for a in cp["library"]]))
    vsc_share = float(np.mean([a["vsc_laps"].any() for a in cp["library"]]))
    coef, icpt = pm.coefs(r.circuitId)
    pz = lambda adv, gap: 1 / (1 + np.exp(-(icpt + coef[0] * adv + coef[1] * max(adv, 0) + coef[2] * gap + coef[3] * adv * gap)))
    out = {
        "race": {"season": season, "round": rnd, "name": r["name"], "circuit": r.circuitId, "laps": n_laps,
                 "ref_lap_s": ref, "pit_loss_s": float(cp["pit_loss"]), "dirty_air_s": float(cp["air1"]),
                 "tyre_wear_s_per_lap": {c: float(cp[f"deg_{c}"]) for c in DRY},
                 "compound_offset_s": {c: float(cp[f"off_{c}"]) for c in DRY},
                 "fuel_s_per_lap": float(cp["fuel"]), "warmup_penalty_s": warm,
                 "sc_race_share": sc_share, "vsc_race_share": vsc_share,
                 "pass_prob_0_5s_faster": float(pz(0.5, 0.8)), "pass_prob_1s_faster": float(pz(1.0, 0.8)),
                 "races_of_history_here": int(cp["n_hist"]),
                 "overtaking_vs_average": float(np.exp(pm.circ.get(r.circuitId, 0.0)))},
        "plans": [{"name": p["name"], "stops": p["stops"], "compounds": p["comps"], "time_delta_s": float(p["delta"])}
                  for p in plans],
        "drivers": sorted(drivers, key=lambda d: d["pred"]),
        "pit_battles": pairs,
    }
    if "order" in g and g["order"].notna().all():
        out["actual"] = dict(zip(g.driverId, g["order"].astype(int)))
    return out


def _sim_forced(pace, sd, slot, p_dnf, n_laps, cp, pm_coef, start, rng, plans, assign, ref, pit, record=False, **kw):
    """simulate() with an explicit plan per (sim, driver)."""
    S = assign.shape[0]
    cp = dict(cp)
    # one library entry per sim carrying that sim's plans; SC pattern from a random earlier race
    base = cp["library"]
    lib = []
    pick = rng.integers(0, len(base), S)
    for s in range(S):
        a = base[pick[s]]
        lib.append({"sc_laps": a["sc_laps"], "vsc_laps": a["vsc_laps"],
                    "plans": [plan_frac(plans[k], n_laps) for k in assign[s]]})
    cp["library"] = lib
    return simulate(pace, sd, slot, p_dnf, n_laps, cp, pm_coef, start, rng, n_sims=S, ref=ref,
                    pit_loss=pit, record=record, forced=True, **kw)


if __name__ == "__main__":
    season, rnd = int(sys.argv[1]), int(sys.argv[2])
    rep = build(season, rnd)
    path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(RB.ROOT, "data", "engineer", f"{season}_{rnd:02d}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(rep, open(path, "w"), separators=(",", ":"), default=float)
    print("wrote", path)
