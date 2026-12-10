import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_RES = _os.environ.get("XF_RES", _os.path.join(_ROOT, "reports", "xfield"))
_LAPS = _os.environ.get("F1_LAP_DATA", _os.path.join(_ROOT, "..", "F1_lap_data"))  # clone of the private lap-data repo
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, _ROOT); sys.path.insert(0, _os.path.join(_ROOT, 'experiments'))
from scipy.stats import spearmanr
from ratings import add_ratings
f = pd.read_parquet(_ROOT + '/data/cache/feats.parquet')
t=time.time(); r = add_ratings(f); print('secs', round(time.time()-t,1))
r.to_parquet(_ROOT + '/data/cache/feats_ratings.parquet')
sign = {'elo_d':-1,'elo_c':-1,'wl_mu':-1,'kfq_tot':1,'kfr_tot':1,'q_pct':1,'d_finish_l':1,'grid_pct':1}
for per,(a,b) in {'tune 2016-21':(2016,2021),'test 2022-26':(2022,2026)}.items():
    d = r[(r.season>=a)&(r.season<=b)&r.order.notna()]
    out={}
    for c,s in sign.items():
        out[c]=np.nanmean([spearmanr(s*g[c].fillna(g[c].max() if s>0 else g[c].min()), g.order).statistic for _,g in d.groupby('raceId')])
    print(per, {k:round(v,3) for k,v in out.items()})
