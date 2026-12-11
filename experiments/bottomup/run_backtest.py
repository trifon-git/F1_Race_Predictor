"""Walk-forward backtest of the bottom-up timing simulator (115 races, 2022-26, post-quali).

usage: python run_backtest.py tune|test [name] [key=value ...]
"""
import os, sys, pickle, time, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from f1predictor.data import load_data
from f1predictor.model import dnf_probability, _finished
from f1predictor.backtest import race_metrics
from predict import pit_offsets, kalman_priors, circuit_model, PassModel, start_model, long_runs, simulate

OUT = os.path.join(ROOT, "reports", "bottomup"); os.makedirs(OUT, exist_ok=True)
D = load_data()
F = pd.read_parquet(ROOT + "/data/cache/feats.parquet")
A = pickle.load(open(ROOT + "/data/cache/timing_sessions.pkl", "rb"))
LP = pd.read_parquet(ROOT + "/data/cache/laps_mapped.parquet",
                     columns=["raceId", "session", "driverId", "Compound", "LapTime", "TyreLife", "Stint",
                              "pit_in", "pit_out", "green"])
LP = LP[LP.session.isin(["FP1", "FP2", "FP3"])]
RACES = D.races.set_index("raceId")
TEAM_OF = {r: dict(zip(g.driverId, g.constructorId)) for r, g in F.groupby("raceId")}
KP = kalman_priors(A, F).set_index(["raceId", "driverId"])

_cp, _lr, _rows = {}, {}, {}
GENERIC = tuple(os.environ.get("BU_GENERIC", "").split(",")) if os.environ.get("BU_GENERIC") else ()
def cp_for(rid):
    if rid not in _cp:
        r = RACES.loc[rid]; _cp[rid] = circuit_model(A, r.circuitId, r.date, GENERIC)
    return _cp[rid]

def lr_for(rid):
    if rid not in _lr:
        _lr[rid] = long_runs(LP, rid, cp_for(rid))
    return _lr[rid]

X_COLS = ["k_mean", "q_gap", "lr", "lr_na", "sp", "sp_na", "fp"]
def rows_for(rid):
    """Pre-race inputs per driver (everything known before lights out)."""
    if rid in _rows:
        return _rows[rid]
    g = F[F.raceId == rid][["driverId", "q_gap", "fp_gap_best"]].copy()
    k = KP.loc[rid].reindex(g.driverId)
    g["k_mean"] = k["k_mean"].to_numpy(); g["k_var"] = k["k_var"].to_numpy()
    g["k_mean"] = g["k_mean"] - g["k_mean"].median()
    cen = lambda s: (s - s.median()).fillna((s.quantile(0.85) - s.median()) if s.notna().any() else 0)
    g["q_gap"] = cen(g["q_gap"]).clip(-3, 5)
    g["fp"] = cen(g["fp_gap_best"]).clip(-3, 5)
    lr = g.driverId.map(lr_for(rid))
    g["lr_na"] = lr.isna().astype(float); g["lr"] = (lr - lr.median()).fillna(0) if lr.notna().any() else 0.0
    sp_a = A.get((rid, "Sprint"))                      # this weekend's sprint ran before the race
    sp = g.driverId.map(sp_a["pace"]) if sp_a is not None else pd.Series(np.nan, index=g.index)
    g["sp_na"] = sp.isna().astype(float); g["sp"] = (sp - sp.median()).fillna(0).clip(-3, 3) if sp.notna().any() else 0.0
    ra = A.get((rid, "Race"))                          # target: realised race pace (training rows only)
    g["y"] = g.driverId.map(ra["pace"]) if ra is not None and not ra["wet"] else np.nan
    g["nclean"] = g.driverId.map(ra["nclean"]) if ra is not None else np.nan
    _rows[rid] = g
    return g

def pace_regression(date, alpha=3.0):
    past = [r for r in F[(F.date < date) & (F.date >= date - pd.Timedelta(days=365 * 3))].raceId.unique()]
    T = pd.concat([rows_for(r) for r in past])
    T = T[(T.nclean >= 10) & T.y.abs().lt(4)]
    X = np.c_[np.ones(len(T)), T[X_COLS].to_numpy(float)]
    beta = np.linalg.solve(X.T @ X + np.diag([0] + [alpha] * len(X_COLS)), X.T @ T.y.to_numpy())
    sd = float(np.std(T.y.to_numpy() - X @ beta))
    return beta, sd

def scheduled_laps(r):
    """Scheduled distance (F1DB's `laps` is the distance actually run, which leaks red-flag shortenings)."""
    if r.courseLength == r.courseLength and r.courseLength > 0:
        return int(np.ceil((260.0 if r.circuitId == "monaco" else 305.0) / r.courseLength))
    return int(r.laps)

def predict_race(rid, n_sims=800, pass_scale=1.0, sd_mult=1.0, noise_mult=1.0, seed=0, record=False, team_pit=1.0, skill=1.0, **simkw):
    r = RACES.loc[rid]
    g = F[F.raceId == rid].reset_index(drop=True)
    x = rows_for(rid).set_index("driverId").loc[g.driverId]
    beta, sd = pace_regression(r.date)
    pace = np.c_[np.ones(len(x)), x[X_COLS].to_numpy(float)] @ beta
    cp = cp_for(rid)
    ref = cp["ref_lap"] if np.isfinite(cp["ref_lap"]) else float(r.courseLength / 0.055 if r.courseLength == r.courseLength else 90)
    pm = PassModel(A, r.date)
    st = start_model(A, r.date)
    slot = g["grid_pct"].fillna(1.0).rank(method="first").to_numpy()
    past = F[(F.date < r.date) & (F.season >= r.season - 2) & F.order.notna()]
    p_dnf = dnf_probability(g, float(1 - _finished(past).mean()))
    if skill > 0:
        t_att, t_def, d_att, d_def = pm.skills(TEAM_OF)
        g["ovt_att_car"] = g.constructorId.map(t_att).fillna(0.0); g["ovt_att_drv"] = g.driverId.map(d_att).fillna(0.0)
        g["ovt_def_car"] = g.constructorId.map(t_def).fillna(0.0); g["ovt_def_drv"] = g.driverId.map(d_def).fillna(0.0)
        simkw["att"] = skill * (g["ovt_att_car"] + g["ovt_att_drv"]).to_numpy()
        simkw["dfn"] = skill * (g["ovt_def_car"] + g["ovt_def_drv"]).to_numpy()
    po = pit_offsets(A, F, r.date)
    g["pit_offset"] = g.constructorId.map(po).fillna(0.0) * team_pit
    pit = cp["pit_loss"] + g["pit_offset"].to_numpy()
    rng = np.random.default_rng(seed)
    out = simulate(pace, np.full(len(g), sd * sd_mult), slot, p_dnf, scheduled_laps(r), cp, pm.coefs(None if 'pass' in GENERIC else r.circuitId), st, rng,
                   n_sims=n_sims, pass_scale=pass_scale, ref=ref, noise_mult=noise_mult, record=record, pit_loss=pit, **simkw)
    pos, fin = out[0], out[1]
    g["exp_pos"] = pos.mean(0)
    # order by expected position when classified: retirements are near-random and only add noise to the order
    g["exp_pos_fin"] = np.where(fin, pos, 0).sum(0) / np.maximum(fin.sum(0), 1); g["p_win"] = (pos == 1).mean(0)
    g["p_podium"] = (pos <= 3).mean(0); g["p_points"] = (pos <= 10).mean(0)
    g["pred_order"] = g["exp_pos_fin"].rank(method="first").astype(int)
    g["pace_pred"] = pace
    return (g, out, cp, pm, x) if record else g

def evaluate(races, **kw):
    ms, ps = [], []
    for i, rid in enumerate(races):
        g = predict_race(rid, **kw).sample(frac=1, random_state=i)
        ms.append({"raceId": rid, "season": int(g.season.iloc[0]), **race_metrics(g)})
        ps.append(g[["raceId", "season", "driverId", "pred_order", "order", "exp_pos", "p_win", "p_podium", "p_points", "pace_pred"]])
    return pd.DataFrame(ms), pd.concat(ps)

def show(name, m):
    print(name, "spearman %.4f winner %.3f podium %.3f logloss %.3f brier %.4f" % tuple(
        m[c].mean() for c in ["spearman", "winner", "podium_hits", "winner_logloss", "podium_brier"]), flush=True)

if __name__ == "__main__":
    what = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "sim"
    kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])}
    for k in ("n_sims", "seed"):
        if k in kw: kw[k] = int(kw[k])
    if what == "tune":
        races = F[F.season == 2021].raceId.unique().tolist()
        t = time.time(); m, _ = evaluate(races, **kw); show(f"tune2021 {kw} ({time.time()-t:.0f}s)", m)
    else:
        races = pd.read_csv(ROOT + "/reports/backtest_post_quali_races.csv").query("method=='model'").raceId.tolist()
        t = time.time(); m, p = evaluate(races, **kw); show(f"test {name} {kw} ({time.time()-t:.0f}s)", m)
        m.to_csv(f"{OUT}/{name}__races.csv", index=False); p.to_csv(f"{OUT}/{name}__preds.csv", index=False)
