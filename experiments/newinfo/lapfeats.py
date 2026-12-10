"""New information from lap timing + a track-similarity transfer feature.

Writes data/cache/new_*.parquet tables keyed by (raceId, driverId), every value
computed only from sessions before the race (or from this weekend's practice).

  racepace : 'expected-goals' form. Race results are noisy (safety cars, DNFs,
             strategy luck); the median clean green-flag lap is a much cleaner
             read of how fast a driver/car really was. EWM over past races.
             Also 'luck' = actual finish minus pace-implied finish.
  start    : launch / lap-1 skill: places gained on lap 1 vs grid, EWM.
  longrun  : this weekend's practice long-run pace (race-sim laps), per compound
             and session, vs the field.
  simtrack : team's qualifying-pace residual at *similar* circuits (by average
             speed, corner density, street/permanent), time-decayed.
"""
import os, sys, glob, math
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
from f1predictor.data import load_data
from f1predictor import config
from lapsim import load_laps, DRY
LAPS = os.environ.get("F1_LAP_DATA", "/home/user/f1_lap_data")
D = load_data()
F = pd.read_parquet(ROOT + "/data/cache/feats.parquet")[["raceId", "driverId", "constructorId", "season", "date", "order", "grid_pct"]]
races = D.races.set_index("raceId")
LP = load_laps(sorted(glob.glob(LAPS + "/data/laps/laps_*.parquet")), D.races, D.drivers, D.results)
print("laps", len(LP), "races", LP.raceId.nunique(), flush=True)

# ------------------------------------------------------------ per-race measurements
R = LP[LP.session == "Race"]
meas = []
for rid, g in R.groupby("raceId"):
    clean = g[g.green & ~g.pit_lap & (g.LapNumber > 1) & g.Compound.isin(DRY)]
    if clean.driverId.nunique() < 10:
        continue
    med = clean.groupby("driverId")["LapTime"].transform("median")
    clean = clean[clean.LapTime < med * 1.04]
    n = clean.groupby("driverId").size()
    dm = clean.groupby("driverId")["LapTime"].median()[n >= 8]
    pace = (dm / dm.median() - 1) * 100
    l1 = g[g.LapNumber == 1].drop_duplicates("driverId").set_index("driverId")
    gain = (l1.GridPosition - l1.Position).where(l1.GridPosition > 0)
    m = pd.DataFrame({"pace": pace.clip(-3, 4)}).join(gain.rename("l1gain"), how="outer")
    m["pace_rank"] = m.pace.rank()
    m["raceId"] = rid
    meas.append(m.reset_index().rename(columns={"index": "driverId"}))
M = pd.concat(meas)
M = M.merge(F[["raceId", "driverId", "constructorId", "order"]], on=["raceId", "driverId"], how="left")
M["luck"] = M.pace_rank - M.groupby("raceId")["order"].rank()   # + = finished better than pace
print("race measurements", M.raceId.nunique(), flush=True)

# ------------------------------------------------------------ walk-forward EWMs
class E:
    def __init__(s, hl): s.a = 1 - 0.5 ** (1 / hl); s.n = 0.0; s.d = 0.0
    def add(s, x):
        if x is None or not np.isfinite(x): return
        s.n = s.n * (1 - s.a) + x; s.d = s.d * (1 - s.a) + 1
    def shrink(s, k): s.n *= k; s.d *= k
    @property
    def v(s): return s.n / s.d if s.d > 1e-9 else np.nan

from collections import defaultdict
dS = defaultdict(lambda: {k: E(h) for k, h in [("pace_s", 3), ("pace_l", 10), ("l1", 8), ("luck", 5)]})
cS = defaultdict(lambda: {k: E(h) for k, h in [("pace_s", 3), ("pace_l", 8)]})
order = F.drop_duplicates("raceId").sort_values("date")
Mby = {k: g for k, g in M.groupby("raceId")}
rows, cur = [], None
for _, rr in order.iterrows():
    rid, season = rr.raceId, rr.season
    if season != cur:
        cur = season
        if season in config.REG_RESET_SEASONS:
            for st in cS.values():
                for e in st.values(): e.shrink(0.25)
            for st in dS.values():
                for k in ("pace_s", "pace_l"): st[k].shrink(0.5)
    ent = F[F.raceId == rid]
    for _, e in ent.iterrows():
        d, c = dS[e.driverId], cS[e.constructorId]
        rows.append(dict(raceId=rid, driverId=e.driverId, d_rpace_s=d["pace_s"].v, d_rpace_l=d["pace_l"].v,
                         d_l1gain=d["l1"].v, d_luck=d["luck"].v, c_rpace_s=c["pace_s"].v, c_rpace_l=c["pace_l"].v))
    m = Mby.get(rid)
    if m is not None:
        for _, x in m.iterrows():
            st = dS[x.driverId]
            st["pace_s"].add(x.pace); st["pace_l"].add(x.pace); st["l1"].add(x.l1gain); st["luck"].add(x.luck)
        for c, g in m.dropna(subset=["constructorId"]).groupby("constructorId"):
            v = g.pace.min()
            cS[c]["pace_s"].add(v); cS[c]["pace_l"].add(v)
T = pd.DataFrame(rows)
# drivers' pace relative to the car (teammate-free): pace minus team pace
T["d_rpace_vs_car"] = T.d_rpace_l - T.c_rpace_l
T.to_parquet(ROOT + "/data/cache/new_racepace.parquet")
print("racepace", T.notna().mean().round(2).to_dict(), flush=True)

# ------------------------------------------------------------ practice long runs
P = LP[LP.session.isin(["FP1", "FP2", "FP3"]) & LP.Compound.isin(DRY) & ~LP.pit_lap & LP.green]
best = P.groupby(["raceId", "session", "driverId"])["LapTime"].transform("min")
P = P[(P.LapTime < best * 1.06) & (P.LapTime > best * 1.005)]
P = P[P.groupby(["raceId", "session", "driverId", "Stint"])["LapTime"].transform("size") >= 5]
s = P.groupby(["raceId", "session", "Compound", "driverId"]).agg(t=("LapTime", "median"), age=("TyreLife", "median"), n=("LapTime", "size")).reset_index()
s = s[s.groupby(["raceId", "session", "Compound"])["driverId"].transform("size") >= 5]
s["gap"] = s.groupby(["raceId", "session", "Compound"])["t"].transform(lambda x: (x / x.median() - 1) * 100)
lr = s.groupby(["raceId", "driverId"]).apply(lambda g: np.average(g.gap, weights=g.n), include_groups=False).clip(-3, 3).rename("fp_longrun").reset_index()
lr["fp_longrun_n"] = s.groupby(["raceId", "driverId"])["n"].sum().values
lr = lr.merge(F[["raceId", "driverId", "constructorId"]], on=["raceId", "driverId"])
lr["fp_longrun_team"] = lr.groupby(["raceId", "constructorId"])["fp_longrun"].transform("min")
lr["fp_longrun_rank"] = lr.groupby("raceId")["fp_longrun"].rank(pct=True)
lr.drop(columns="constructorId").to_parquet(ROOT + "/data/cache/new_longrun.parquet")
print("longrun races", lr.raceId.nunique(), flush=True)

# ------------------------------------------------------------ track-similarity transfer
q = D.quali.merge(D.races[["raceId", "date", "season", "circuitId", "courseLength", "turns", "circuitType"]], on="raceId")
q = q.dropna(subset=["qBest"])
q["pole"] = q.groupby("raceId")["qBest"].transform("min")
q = q[q.qBest < q.pole * 1.07]
tq = q.groupby(["raceId", "constructorId"]).agg(gap=("qBest", "min"), pole=("pole", "first")).reset_index()
tq["gap"] = (tq.gap / tq.pole - 1) * 100
desc = q.drop_duplicates("raceId").set_index("raceId")
desc["speed"] = desc.courseLength / (desc.pole / 3600)        # km/h
desc["cpk"] = desc.turns / desc.courseLength
desc["street"] = (desc.circuitType == "STREET").astype(float)
desc["date"] = pd.to_datetime(desc.date)
# circuit-level descriptor = median over years (layout changes are minor)
cd = desc.groupby("circuitId")[["speed", "cpk", "street"]].median()
z = (cd - cd.mean()) / cd.std()
z["street"] *= 0.7
all_r = races.copy(); all_r["date"] = pd.to_datetime(all_r.date)
tq = tq.merge(desc[["date", "circuitId", "season"]], left_on="raceId", right_index=True)
tq = tq.sort_values("date")
# residual vs the team's form at that time (EWM over previous races)
res, st = [], defaultdict(lambda: E(4)); cur = None
for rid, g in tq.groupby("raceId", sort=False):
    season = g.season.iloc[0]
    if season != cur:
        cur = season
        if season in config.REG_RESET_SEASONS:
            st.clear()
    for _, x in g.iterrows():
        f = st[x.constructorId].v
        res.append((rid, x.constructorId, x.date, x.circuitId, x.season, x.gap - f if np.isfinite(f) else np.nan))
        st[x.constructorId].add(x.gap)
RS = pd.DataFrame(res, columns=["raceId", "constructorId", "date", "circuitId", "season", "resid"]).dropna()
out = []
ents = F.merge(all_r[["circuitId"]], left_on="raceId", right_index=True)
for rid, g in ents.groupby("raceId"):
    date = pd.Timestamp(g.date.iloc[0]); cid = g.circuitId.iloc[0]
    if cid not in z.index:
        continue
    past = RS[(RS.date < date) & (RS.date > date - pd.Timedelta(days=730))]
    if past.empty:
        continue
    d2 = ((z.loc[past.circuitId].to_numpy() - z.loc[cid].to_numpy()) ** 2).sum(1)
    sim = np.exp(-d2 / 2)
    decay = 0.5 ** ((date - past.date).dt.days.to_numpy() / 365)
    same_era = (past.season.to_numpy() >= max([s for s in config.REG_RESET_SEASONS if s <= g.season.iloc[0]]))
    w = sim * decay * np.where(same_era, 1.0, 0.3)
    past = past.assign(w=w, wr=w * past.resid)
    agg = past.groupby("constructorId")[["w", "wr"]].sum()
    val = (agg.wr / (agg.w + 0.5)).rename("c_simtrack")
    gg = g[["raceId", "driverId", "constructorId"]].merge(val, left_on="constructorId", right_index=True, how="left")
    out.append(gg)
ST = pd.concat(out).drop(columns="constructorId")
ST["circ_speed_z"] = ST.raceId.map(lambda r: z.loc[races.loc[r, "circuitId"], "speed"] if races.loc[r, "circuitId"] in z.index else np.nan)
ST.to_parquet(ROOT + "/data/cache/new_simtrack.parquet")
print("simtrack", ST.c_simtrack.notna().mean().round(2), flush=True)
