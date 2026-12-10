import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_RES = _os.environ.get("XF_RES", _os.path.join(_ROOT, "reports", "xfield"))
_LAPS = _os.environ.get("F1_LAP_DATA", _os.path.join(_ROOT, "..", "F1_lap_data"))  # clone of the private lap-data repo
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, _ROOT); sys.path.insert(0, _os.path.join(_ROOT, 'experiments'))
from scipy.stats import spearmanr
from ratings import add_ratings
f = pd.read_parquet(_ROOT + '/data/cache/feats.parquet')
def score(r, col, sign, a=2016, b=2021):
    d = r[(r.season>=a)&(r.season<=b)&r.order.notna()]
    return np.nanmean([spearmanr(sign*g[col].fillna(g[col].max() if sign>0 else g[col].min()), g.order).statistic for _,g in d.groupby('raceId')])
base = dict(obs_sd=0.35, q_d=0.02, q_c=0.06, p0_d=0.3, p0_c=1.0, reset_sd=0.8)
for k in [8, 16, 24, 40]:
    print('elo k', k, round(score(add_ratings(f, {'elo_k':k}), 'elo_c', -1),3), round(score(add_ratings(f, {'elo_k':k}), 'elo_d', -1),3))
for td, tc in itertools.product([0.1,0.3,1.0],[0.3,0.8,2.0]):
    print('wl', td, tc, round(score(add_ratings(f, {'wl':dict(tau_d=td, tau_c=tc)}), 'wl_mu', -1),3))
for qc, obs in itertools.product([0.03,0.06,0.12],[0.2,0.35,0.6]):
    print('kfq', qc, obs, round(score(add_ratings(f, {'kfq':{**base,'q_c':qc,'obs_sd':obs}}), 'kfq_tot', 1),3))
rb = dict(obs_sd=0.22, q_d=0.01, q_c=0.03, p0_d=0.15, p0_c=0.25, reset_sd=0.2)
for qc, obs in itertools.product([0.015,0.03,0.06],[0.15,0.22,0.35]):
    print('kfr', qc, obs, round(score(add_ratings(f, {'kfr':{**rb,'q_c':qc,'obs_sd':obs}}), 'kfr_tot', 1),3))
