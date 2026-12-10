"""Walk-forward backtest of the lap-by-lap simulator."""
import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_RES = _os.environ.get("XF_RES", _os.path.join(_ROOT, "reports", "xfield"))
_LAPS = _os.environ.get("F1_LAP_DATA", _os.path.join(_ROOT, "..", "F1_lap_data"))  # clone of the private lap-data repo
import sys, glob, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, _ROOT); sys.path.insert(0, _os.path.join(_ROOT, 'experiments'))
from f1predictor.data import load_data
from f1predictor.model import dnf_probability, _finished
from f1predictor.backtest import race_metrics
from lapsim import load_laps, race_stats, long_runs, simulate_race, SimParams, DRY

D = load_data()
F = pd.read_parquet(_ROOT + '/data/cache/feats_ratings.parquet')
LP = load_laps(sorted(glob.glob(_LAPS + '/data/laps/laps_*.parquet')), D.races, D.drivers, D.results)
W = pd.read_parquet(_LAPS + '/data/laps/weather_all.parquet')
W['session'] = W['session'].replace({'Practice 1': 'FP1', 'Practice 2': 'FP2', 'Practice 3': 'FP3'})
W = W.merge(D.races[['raceId', 'season', 'round']].rename(columns={'season': 'year'}), on=['year', 'round'])
TT = W[W.session == 'Race'].groupby('raceId')['TrackTemp'].mean()                 # race-day track temp
TT_FP = W[W.session.isin(['FP1','FP2','FP3'])].groupby('raceId')['TrackTemp'].mean()
RAIN = W[W.session == 'Race'].groupby('raceId')['Rainfall'].apply(lambda s: s.astype(str).str.lower().eq('true').mean())
ST = race_stats(LP).set_index('raceId')
ST['temp'] = TT.reindex(ST.index)
dates = D.races.set_index('raceId')['date']
ST['date'] = dates.reindex(ST.index)
ST['deg_mean'] = ST[[f'deg_{c}' for c in DRY]].mean(1)
print('laps', len(LP), 'races with stats', len(ST), 'unmapped drivers', LP.driverId.isna().sum(), flush=True)

def shrink(vals, prior, k=2.0):
    vals = vals.dropna()
    return (vals.sum() + k * prior) / (len(vals) + k) if len(vals) else prior

def circuit_params(rid, cid, date, use_temp, weekend_deg):
    past = ST[ST.date < date]
    past = past[past.date >= date - pd.Timedelta(days=365 * 4)]
    at = past[past.circuitId == cid]
    p = {}
    for c in DRY:
        g = past[f'deg_{c}'].clip(-0.05, 0.3).median()
        p[f'deg_{c}'] = shrink(at[f'deg_{c}'].clip(-0.05, 0.3), g)
        if c != 'SOFT':
            p[f'off_{c}'] = shrink(at.get(f'off_{c}', pd.Series(dtype=float)).clip(-1, 3), past[f'off_{c}'].clip(-1, 3).median())
    p['pit_loss'] = shrink(at['pit_loss'], past['pit_loss'].median())
    p['sc_rate'] = shrink(at['sc_starts'] / at['n_laps'], (past['sc_starts'] / past['n_laps']).median(), k=3)
    p['ref_lap'] = at['ref_lap'].iloc[-1] if len(at) else np.nan
    p['fuel'] = past['fuel'].clip(0, 0.12).median()
    mult = 1.0
    if use_temp:
        # pooled slope of (deg / circuit-mean deg) on (track temp - circuit-mean temp), past races only
        q = past.dropna(subset=['temp', 'deg_mean'])
        q = q[q.deg_mean > 0.005]
        cm = q.groupby('circuitId')[['deg_mean', 'temp']].transform('mean')
        x, y = (q.temp - cm.temp).to_numpy(), (q.deg_mean / cm.deg_mean - 1).clip(-1, 2).to_numpy()
        b = (x @ y) / (x @ x + 50) if len(x) > 10 else 0.0       # ridge-shrunk slope
        t_now = TT_FP.get(rid, np.nan)                            # forecast proxy: practice track temp
        t_circ = at['temp'].mean()
        if not np.isnan(t_now) and not np.isnan(t_circ):
            mult = float(np.clip(1 + b * (t_now - t_circ), 0.5, 2.0))
        p['temp_slope'] = b
    for c in DRY:
        p[f'deg_{c}'] *= mult
    if weekend_deg:
        wd = weekend_degradation(rid)
        for c, (v, n) in wd.items():
            w = n / (n + 40)                                     # 40 laps of long runs ~ equal weight to prior
            p[f'deg_{c}'] = (1 - w) * p[f'deg_{c}'] + w * v
    return p

def weekend_degradation(rid):
    """Degradation slope per compound from this weekend's practice long runs."""
    pr = LP[(LP.raceId == rid) & LP.session.isin(['FP1','FP2','FP3']) & LP.Compound.isin(DRY) & ~LP.pit_lap & LP.green]
    out = {}
    if pr.empty: return out
    best = pr.groupby(['session','driverId']).LapTime.transform('min')
    pr = pr[(pr.LapTime < best * 1.06) & (pr.LapTime > best * 1.005)]
    pr = pr[pr.groupby(['session','driverId','Stint']).LapTime.transform('size') >= 6]
    for c, g in pr.groupby('Compound'):
        # within-stint slope (demeaned), fuel burn subtracted with a typical 0.06 s/lap
        y = g.LapTime + 0.06 * (g.LapNumber - g.groupby(['session','driverId','Stint']).LapNumber.transform('mean'))
        x = g.TyreLife - g.groupby(['session','driverId','Stint']).TyreLife.transform('mean')
        y = y - y.groupby([g.session, g.driverId, g.Stint]).transform('mean')
        if (x ** 2).sum() > 50:
            out[c] = (float(np.clip((x * y).sum() / (x ** 2).sum(), -0.05, 0.3)), len(g))
    return out

# ---------------------------------------------- long runs and pace regression
LR = {}
def lr_for(rid, date):
    if rid not in LR:
        cid = D.races.set_index('raceId').loc[rid, 'circuitId']
        LR[rid] = long_runs(LP, rid, circuit_params(rid, cid, date, False, False))
    return LR[rid]

PACE_X = ['q_gap', 'lr', 'lr_na', 'fp_gap_best', 'kfr_tot']
def pace_rows(rid, date):
    g = F[F.raceId == rid][['driverId', 'q_gap', 'fp_gap_best', 'kfr_tot']].copy()
    lr = lr_for(rid, date)
    g['lr'] = g.driverId.map(lr)
    g['lr_na'] = g.lr.isna().astype(float)
    g['lr'] = g.lr.fillna(g.lr.median() if g.lr.notna().any() else 0)
    for c in ['q_gap', 'fp_gap_best', 'kfr_tot']:
        g[c] = (g[c] - g[c].median()).fillna(g[c].quantile(0.8) - g[c].median() if g[c].notna().any() else 0)
    g['lr'] = g['lr'] - g['lr'].median()
    if rid in ST.index:
        g['y'] = g.driverId.map(ST.loc[rid, 'pace'])
    return g

PR = {}
def pace_model(date, use_lr=True):
    past = [r for r in ST.index if ST.loc[r, 'date'] < date and ST.loc[r, 'date'] >= date - pd.Timedelta(days=365 * 3)]
    rows = []
    for r in past:
        if r not in PR: PR[r] = pace_rows(r, ST.loc[r, 'date'])
        rows.append(PR[r])
    T = pd.concat(rows).dropna(subset=['y'])
    T = T[T.y.abs() < 4]
    cols = PACE_X if use_lr else ['q_gap', 'fp_gap_best', 'kfr_tot']
    X = np.c_[np.ones(len(T)), T[cols].to_numpy()]
    beta = np.linalg.solve(X.T @ X + np.diag([0] + [1.0] * len(cols)), X.T @ T.y.to_numpy())
    sd = np.std(T.y.to_numpy() - X @ beta)
    return cols, beta, sd

def sim_race(rid, prm, use_temp=False, weekend_deg=False, use_lr=True, sd_mult=1.0, seed=0, team_deg=False):
    race = D.races.set_index('raceId').loc[rid]
    date, cid = race['date'], race['circuitId']
    g = F[F.raceId == rid].reset_index(drop=True)
    cp = circuit_params(rid, cid, date, use_temp, weekend_deg)
    cols, beta, sd = pace_model(date, use_lr)
    pr = pace_rows(rid, date).set_index('driverId').loc[g.driverId]
    pace_pct = np.c_[np.ones(len(pr)), pr[cols].to_numpy()] @ beta
    ref = cp['ref_lap'] if not np.isnan(cp['ref_lap']) else 90.0
    pace_s = pace_pct / 100 * ref
    sd_s = np.full(len(g), sd / 100 * ref * sd_mult)
    grid = g['grid_pct'].fillna(1.0).to_numpy() + np.arange(len(g)) * 1e-6
    past = F[(F.date < date) & (F.season >= race['season'] - 2) & F.order.notna()]
    p_dnf = dnf_probability(g, float(1 - _finished(past).mean()))
    corr = g['circuit_grid_corr'].iloc[0]
    corr = 0.6 if np.isnan(corr) else corr
    thr = prm.base_threshold * float(np.clip(1 + 3 * (corr - 0.6), 0.3, 2.5))
    deg = {c: cp[f'deg_{c}'] for c in DRY}
    off = {'SOFT': 0.0, 'MEDIUM': cp['off_MEDIUM'], 'HARD': cp['off_HARD']}
    dd = team_deg_delta(g, date) if team_deg else None
    pos = simulate_race(pace_s, sd_s, grid, p_dnf, int(race['laps']), deg, off, cp['pit_loss'], cp['sc_rate'], thr, prm, seed, dd)
    g['exp_pos'] = pos.mean(0)
    g['p_win'] = (pos == 1).mean(0); g['p_podium'] = (pos <= 3).mean(0); g['p_points'] = (pos <= 10).mean(0)
    g['pred_order'] = g['exp_pos'].rank(method='first').astype(int)
    g['sim_pace'] = pace_pct
    return g, cp

def team_deg_delta(g, date):
    """Team's extra tyre wear vs the field: exponentially weighted over its past races (half-life 5 races)."""
    past = ST[ST.date < date].sort_values('date').tail(60)
    out = []
    for _, r in g.iterrows():
        vals = []
        for rid2, row in past.iterrows():
            f2 = F[(F.raceId == rid2) & (F.constructorId == r.constructorId)]
            v = [row.ddeg.get(d) for d in f2.driverId if row.ddeg.get(d) is not None]
            if v: vals.append(np.mean(v))
        if vals:
            w = 0.5 ** (np.arange(len(vals))[::-1] / 5)
            out.append(float(np.sum(w * vals) / (w.sum() + 1)))
        else:
            out.append(0.0)
    return np.array(out)

def evaluate(races, **kw):
    out, preds = [], []
    for rid in races:
        g, cp = sim_race(rid, **kw)
        g = g.sample(frac=1, random_state=1)
        out.append({'raceId': rid, **race_metrics(g)})
        preds.append(g)
    return pd.DataFrame(out), pd.concat(preds)

if __name__ == '__main__':
    have = set(ST.index)
    tune = [r for r in F[F.season == 2021].raceId.unique() if r in have]
    test = pd.read_csv(_RES + '/base__post_quali.csv').query("method=='model'").raceId.tolist()
    print('tune races', len(tune), 'test races', len(test), 'test with lap data', sum(r in have for r in test), flush=True)
    # tune 3 simulator knobs on 2021 only
    best = None
    for bt, ss, sdm in [(1.5, 0.5, 0.6)]:
        m, _ = evaluate(tune, prm=SimParams(base_threshold=bt, sigma_start=ss, n_sims=600), sd_mult=sdm)
        s = m.spearman.mean() - 0.05 * m.winner_logloss.mean()
        print(f'tune thr={bt} start={ss} sd={sdm}: spearman {m.spearman.mean():.3f} winner {m.winner.mean():.2f} ll {m.winner_logloss.mean():.3f}', flush=True)
        if best is None or s > best[0]: best = (s, bt, ss, sdm)
    _, bt, ss, sdm = best
    print('chosen', best, flush=True)
    prm = SimParams(base_threshold=bt, sigma_start=ss, n_sims=1500)
    for name, kw in {'sim_teamdeg': {'use_temp': True, 'weekend_deg': True, 'team_deg': True}}.items():
        t = time.time()
        m, p = evaluate(test, prm=prm, sd_mult=sdm, **kw)
        m.insert(1, 'method', 'model'); m.to_csv(_RES + f'/{name}__post_quali.csv', index=False)
        p.to_csv(_RES + f'/{name}__post_quali_preds.csv', index=False)
        print(name, round(time.time() - t), 'spearman %.4f winner %.3f podium %.3f logloss %.3f brier %.4f' % tuple(m[c].mean() for c in ['spearman','winner','podium_hits','winner_logloss','podium_brier']), flush=True)
