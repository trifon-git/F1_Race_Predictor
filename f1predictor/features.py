"""Turn raw F1DB tables into one row per (race, driver) of strictly pre-race features.

Races are walked in chronological order. For each race we first *read* the
running state (driver/constructor/circuit histories) to build that race's
features and only afterwards *update* the state with the race outcome, so a
row never sees information from its own race or the future (no leakage).

Two feature sets are produced:
  * PRE_QUALI  - what is known after practice (and a sprint, if any)
  * POST_QUALI - adds the qualifying result and the official starting grid
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from . import config
from .data import F1Data

# ---------------------------------------------------------------- feature lists

FORM_FEATURES = [
    # driver
    "d_finish_s", "d_finish_l", "d_quali_s", "d_quali_l", "d_qgap_s", "d_qgap_l",
    "d_points_s", "d_gain_l", "d_dnf_l", "d_tm_qdelta_l", "d_tm_finish_l",
    "d_season_pts_share", "d_starts", "d_circuit_resid", "d_circuit_n",
    "d_wet_resid", "d_prev_finish",
    # constructor
    "c_finish_s", "c_finish_l", "c_quali_s", "c_qgap_s", "c_qgap_l",
    "c_dnf_l", "c_season_pts_share", "c_best_finish_s",
    # context
    "round", "season_frac", "reg_reset", "races_since_reset", "n_entries",
    "street", "circuit_grid_corr", "circuit_dnf_rate", "laps",
    "rain_mm", "rain_hours", "air_temp", "wind_kmh", "wet",
]
WEEKEND_FEATURES = [
    "fp_gap_best", "fp_rank_best", "fp_gap_last", "fp_team_gap", "fp_laps",
    "sprint_pct", "has_sprint",
]
QUALI_FEATURES = [
    "q_pct", "q_gap", "grid_pct", "grid_drop", "pitlane", "tm_q_ahead",
]

PRE_QUALI = FORM_FEATURES + WEEKEND_FEATURES
POST_QUALI = PRE_QUALI + QUALI_FEATURES

MECHANICAL = (
    "engine", "power unit", "gearbox", "transmission", "hydraulic", "electr", "brake",
    "suspension", "oil", "water", "fuel", "turbo", "mgu", "ers", "battery", "exhaust",
    "overheating", "cooling", "clutch", "throttle", "driveshaft", "wheel", "puncture",
    "power", "radiator", "differential", "steering", "mechanical", "pressure", "vibration",
)


def _is_mechanical(reason) -> bool:
    r = str(reason or "").lower()
    return any(k in r for k in MECHANICAL)


class EWM:
    """Exponentially weighted mean that tolerates missing values."""

    __slots__ = ("alpha", "num", "den")

    def __init__(self, halflife: float):
        self.alpha = 1 - 0.5 ** (1 / halflife)
        self.num = 0.0
        self.den = 0.0

    def add(self, x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return
        self.num = self.num * (1 - self.alpha) + x
        self.den = self.den * (1 - self.alpha) + 1

    def shrink(self, keep: float):
        """Discount the history (used when regulations reset)."""
        self.num *= keep
        self.den *= keep

    @property
    def value(self) -> float:
        return self.num / self.den if self.den > 1e-9 else np.nan


def _ewm_factory(hl):
    return lambda: EWM(hl)


SHORT, LONG = 3.0, 10.0


def _weekend_tables(data: F1Data):
    """Practice and sprint aggregates per (race, driver)."""
    p = data.practice.dropna(subset=["fpTime"]).copy()
    p["fastest"] = p.groupby(["raceId", "session"])["fpTime"].transform("min")
    p["gap"] = (p["fpTime"] / p["fastest"] - 1) * 100
    p["n"] = p.groupby(["raceId", "session"])["fpTime"].transform("count")
    p["rank_pct"] = (p["fpPos"] - 1) / (p["n"] - 1).clip(lower=1)
    # wet or red-flagged sessions produce silly gaps: cap them
    p["gap"] = p["gap"].clip(upper=5)
    last_session = p.groupby("raceId")["session"].transform("max")
    agg = p.groupby(["raceId", "driverId"]).agg(
        fp_gap_best=("gap", "min"), fp_rank_best=("rank_pct", "min"), fp_laps=("fpLaps", "sum"),
    )
    last = p[p["session"] == last_session].set_index(["raceId", "driverId"])["gap"].rename("fp_gap_last")
    agg = agg.join(last)
    s = data.sprint.copy()
    s["n"] = s.groupby("raceId")["sprintOrder"].transform("max")
    s["sprint_pct"] = (s["sprintOrder"] - 1) / (s["n"] - 1).clip(lower=1)
    agg = agg.join(s.set_index(["raceId", "driverId"])["sprint_pct"], how="outer")
    return agg


def _entries_for_upcoming(data: F1Data, race: pd.Series) -> pd.DataFrame:
    """Expected entry list for a race without results: the season's entrants
    (race drivers only), falling back to the most recent race's line-up."""
    e = data.entrants[(data.entrants["season"] == race["season"]) & (~data.entrants["testDriver"])]
    rows = []
    for _, r in e.iterrows():
        rounds = r["rounds"]
        if rounds and str(race["round"]) not in str(rounds).strip("[]").replace(" ", "").split(","):
            continue
        rows.append({"raceId": race["raceId"], "driverId": r["driverId"], "constructorId": r["constructorId"]})
    df = pd.DataFrame(rows)
    # quali/grid/practice may already exist for the weekend in progress
    q = data.quali[data.quali["raceId"] == race["raceId"]]
    if not q.empty:
        df = q[["raceId", "driverId", "constructorId"]].copy()
    if df.empty:
        last = data.results[data.results["raceId"] == data.completed_races["raceId"].iloc[-1]]
        df = last[["driverId", "constructorId"]].assign(raceId=race["raceId"])
    # one seat per driver: if a driver appears twice (mid-season move), keep the latest team
    return df.drop_duplicates("driverId", keep="last").reset_index(drop=True)


def build_features(data: F1Data, weather: pd.DataFrame | None = None,
                   upcoming: list[int] | None = None) -> pd.DataFrame:
    """Return the feature table for all completed races (+ optional upcoming race ids).

    `weather` is indexed by raceId with columns rain_mm, rain_hours, air_temp, wind_kmh.
    """
    races = data.races.copy()
    done = set(data.results["raceId"])
    upcoming = set(upcoming or [])
    races = races[races["raceId"].isin(done | upcoming)].sort_values(["date", "round"])

    res = data.results.merge(data.races[["raceId", "season"]], on="raceId")
    res_by_race = {k: g for k, g in res.groupby("raceId")}
    q_by_race = {k: g.set_index("driverId") for k, g in data.quali.groupby("raceId")}
    g_by_race = {k: g.set_index("driverId") for k, g in data.grid.groupby("raceId")}
    wk = _weekend_tables(data)
    wx = weather if weather is not None else pd.DataFrame()

    # running state
    d_state = defaultdict(lambda: {k: EWM(SHORT if k.endswith("_s") else LONG) for k in (
        "finish_s", "finish_l", "quali_s", "quali_l", "qgap_s", "qgap_l", "points_s",
        "gain_l", "dnf_l", "tm_qdelta_l", "tm_finish_l")})
    c_state = defaultdict(lambda: {k: EWM(SHORT if k.endswith("_s") else LONG) for k in (
        "finish_s", "finish_l", "quali_s", "qgap_s", "qgap_l", "dnf_l", "best_finish_s")})
    d_starts = defaultdict(int)
    d_prev_finish = {}
    d_circ = defaultdict(list)          # (driver, circuit) -> residuals vs own form
    d_wet = defaultdict(list)           # driver -> residuals in wet races
    circ_corr = defaultdict(list)       # circuit -> spearman(grid, finish)
    circ_dnf = defaultdict(list)
    season_pts_d = defaultdict(float)
    season_pts_c = defaultdict(float)
    season_pts_total = defaultdict(float)
    season_rounds = races.groupby("season")["round"].max().to_dict()
    last_reset = None
    current_season = None

    rows = []
    for _, race in races.iterrows():
        rid, season, circuit = race["raceId"], race["season"], race["circuitId"]

        if season != current_season:
            current_season = season
            if season in config.REG_RESET_SEASONS:
                last_reset = season
                for st in c_state.values():  # cars change: constructor form mostly resets
                    for e in st.values():
                        e.shrink(0.25)
                for st in d_state.values():
                    for k in ("qgap_s", "qgap_l", "finish_s", "quali_s"):
                        st[k].shrink(0.5)

        if rid in res_by_race:
            entries = res_by_race[rid][["driverId", "constructorId", "order", "position",
                                         "positionText", "grid", "pitlaneStart", "points",
                                         "reasonRetired"]].copy()
        else:
            entries = _entries_for_upcoming(data, race)
        n = len(entries)
        q = q_by_race.get(rid)
        g = g_by_race.get(rid)

        # weather
        w = wx.loc[rid] if (not wx.empty and rid in wx.index) else None
        rain = float(w["rain_mm"]) if w is not None else np.nan
        wet = float(rain >= 1.0) if not np.isnan(rain) else np.nan

        # quali-derived per-driver quantities for this race
        q_info = {}
        if q is not None and len(q):
            pole = q["qBest"].min()
            nq = q["qPos"].max()
            for did, qr in q.iterrows():
                q_info[did] = {
                    "q_pct": (qr["qPos"] - 1) / max(nq - 1, 1) if pd.notna(qr["qPos"]) else np.nan,
                    "q_gap": min((qr["qBest"] / pole - 1) * 100, 7) if pd.notna(qr["qBest"]) else np.nan,
                    "team": qr["constructorId"],
                    "qBest": qr["qBest"],
                }
        grid_info = {}
        if g is not None and len(g):
            ng = g["gridPos"].max()
            for did, gr in g.iterrows():
                grid_info[did] = (gr["gridPos"] - 1) / max(ng - 1, 1) if pd.notna(gr["gridPos"]) else 1.0

        # practice: team best gap
        team_fp = {}
        for _, e in entries.iterrows():
            key = (rid, e["driverId"])
            if key in wk.index and pd.notna(wk.loc[key, "fp_gap_best"]):
                team_fp[e["constructorId"]] = min(team_fp.get(e["constructorId"], 99), wk.loc[key, "fp_gap_best"])

        circ_corr_val = np.mean(circ_corr[circuit][-8:]) if circ_corr[circuit] else np.nan
        circ_dnf_val = np.mean(circ_dnf[circuit][-8:]) if circ_dnf[circuit] else np.nan

        for _, e in entries.iterrows():
            did, cid = e["driverId"], e["constructorId"]
            ds, cs = d_state[did], c_state[cid]
            circ_res = d_circ[(did, circuit)]
            k = len(circ_res)
            row = {
                "raceId": rid, "season": season, "date": race["date"], "driverId": did,
                "constructorId": cid, "circuitId": circuit,
                **{f"d_{name}": e_.value for name, e_ in ds.items()},
                **{f"c_{name}": e_.value for name, e_ in cs.items()},
                "d_season_pts_share": season_pts_d[(season, did)] / season_pts_total[season]
                if season_pts_total[season] else np.nan,
                "c_season_pts_share": season_pts_c[(season, cid)] / season_pts_total[season]
                if season_pts_total[season] else np.nan,
                "d_starts": d_starts[did],
                "d_prev_finish": d_prev_finish.get(did, np.nan),
                "d_circuit_resid": (np.sum(circ_res) / (k + 2)) if k else np.nan,  # shrunk mean
                "d_circuit_n": k,
                "d_wet_resid": (np.sum(d_wet[did]) / (len(d_wet[did]) + 2)) if d_wet[did] else np.nan,
                "round": race["round"],
                "season_frac": race["round"] / season_rounds.get(season, 22),
                "reg_reset": int(season == last_reset),
                "races_since_reset": (season - last_reset) if last_reset else 10,
                "n_entries": n,
                "street": int(race.get("circuitType") == "STREET"),
                "circuit_grid_corr": circ_corr_val,
                "circuit_dnf_rate": circ_dnf_val,
                "laps": race["laps"],
                "rain_mm": rain,
                "rain_hours": float(w["rain_hours"]) if w is not None else np.nan,
                "air_temp": float(w["air_temp"]) if w is not None else np.nan,
                "wind_kmh": float(w["wind_kmh"]) if w is not None else np.nan,
                "wet": wet,
                "has_sprint": int(bool(race["hasSprint"])),
            }
            # weekend
            key = (rid, did)
            if key in wk.index:
                wr = wk.loc[key]
                row.update(fp_gap_best=wr["fp_gap_best"], fp_rank_best=wr["fp_rank_best"],
                           fp_gap_last=wr["fp_gap_last"], fp_laps=wr["fp_laps"], sprint_pct=wr["sprint_pct"])
            else:
                row.update(fp_gap_best=np.nan, fp_rank_best=np.nan, fp_gap_last=np.nan,
                           fp_laps=np.nan, sprint_pct=np.nan)
            row["fp_team_gap"] = team_fp.get(cid, np.nan)
            # quali
            qi = q_info.get(did)
            row["q_pct"] = qi["q_pct"] if qi else np.nan
            row["q_gap"] = qi["q_gap"] if qi else np.nan
            tm = [v for d2, v in q_info.items() if d2 != did and v["team"] == cid]
            row["tm_q_ahead"] = float(qi["q_pct"] < tm[0]["q_pct"]) if (qi and tm) else np.nan
            row["grid_pct"] = grid_info.get(did, np.nan)
            if not grid_info and "grid" in e and pd.notna(e.get("grid")):
                row["grid_pct"] = (e["grid"] - 1) / max(n - 1, 1)
            row["pitlane"] = float(bool(e.get("pitlaneStart", False))) if grid_info or "pitlaneStart" in e else np.nan
            if row["pitlane"] == 1.0:
                row["grid_pct"] = 1.0
            row["grid_drop"] = row["grid_pct"] - row["q_pct"] if qi else np.nan
            # target
            if "order" in e and pd.notna(e.get("order")):
                row["order"] = int(e["order"])
                row["finish_pct"] = (e["order"] - 1) / max(n - 1, 1)
                row["position"] = e["position"]
                row["points"] = e["points"]
            rows.append(row)

        # ----------------------------------------------------------- update state
        if rid not in res_by_race:
            continue
        r = res_by_race[rid]
        fin = {d: (o - 1) / max(n - 1, 1) for d, o in zip(r["driverId"], r["order"])}
        dnf = {d: float(pd.isna(p) and t in ("DNF", "NC")) for d, p, t in zip(r["driverId"], r["position"], r["positionText"])}
        mech = {d: float(dnf[d] and _is_mechanical(rr)) for d, rr in zip(r["driverId"], r["reasonRetired"])}
        teams = dict(zip(r["driverId"], r["constructorId"]))
        by_team = defaultdict(list)
        for d, c in teams.items():
            by_team[c].append(d)

        # expected finish (from pre-race form) -> residuals for circuit/wet skill
        pre = {row_["driverId"]: row_ for row_ in rows[-n:]}
        for d in fin:
            exp = pre[d]["d_finish_l"] if d in pre else np.nan
            if not np.isnan(exp):
                resid = fin[d] - exp
                d_circ[(d, circuit)].append(resid)
                if wet == 1.0:
                    d_wet[d].append(resid)

        valid = r.dropna(subset=["grid"])
        valid = valid[valid["grid"] > 0]
        if len(valid) > 5:
            circ_corr[circuit].append(valid["grid"].corr(valid["order"], method="spearman"))
        circ_dnf[circuit].append(np.mean(list(dnf.values())))

        for d, f in fin.items():
            st = d_state[d]
            st["finish_s"].add(f)
            st["finish_l"].add(f)
            st["dnf_l"].add(mech[d])
            st["points_s"].add(float(r.loc[r["driverId"] == d, "points"].iloc[0]))
            qi = q_info.get(d)
            if qi:
                st["quali_s"].add(qi["q_pct"])
                st["quali_l"].add(qi["q_pct"])
                st["qgap_s"].add(qi["q_gap"])
                st["qgap_l"].add(qi["q_gap"])
            gp = r.loc[r["driverId"] == d, "grid"].iloc[0]
            if pd.notna(gp) and gp > 0 and not dnf[d]:
                st["gain_l"].add((gp - 1) / max(n - 1, 1) - f)
            mates = [m for m in by_team[teams[d]] if m != d]
            if mates:
                m = mates[0]
                st["tm_finish_l"].add(f - fin[m])
                if qi and q_info.get(m) and pd.notna(qi["qBest"]) and pd.notna(q_info[m]["qBest"]):
                    st["tm_qdelta_l"].add(min(max((qi["qBest"] / q_info[m]["qBest"] - 1) * 100, -3), 3))
            d_starts[d] += 1
            d_prev_finish[d] = f
            pts = float(r.loc[r["driverId"] == d, "points"].iloc[0])
            season_pts_d[(season, d)] += pts
            season_pts_c[(season, teams[d])] += pts
            season_pts_total[season] += pts

        for c, ds_ in by_team.items():
            cs = c_state[c]
            cs["finish_s"].add(np.mean([fin[d] for d in ds_]))
            cs["finish_l"].add(np.mean([fin[d] for d in ds_]))
            cs["best_finish_s"].add(min(fin[d] for d in ds_))
            cs["dnf_l"].add(np.mean([mech[d] for d in ds_]))
            qs = [q_info[d] for d in ds_ if d in q_info]
            if qs:
                qp = [x["q_pct"] for x in qs if not np.isnan(x["q_pct"])]
                if qp:
                    cs["quali_s"].add(float(np.mean(qp)))
                gaps = [x["q_gap"] for x in qs if not np.isnan(x["q_gap"])]
                if gaps:
                    cs["qgap_s"].add(min(gaps))
                    cs["qgap_l"].add(min(gaps))

    return pd.DataFrame(rows)
