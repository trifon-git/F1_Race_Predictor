"""Split/Mondrian conformal intervals for finishing position vs the simulator's own 10-90% band."""
import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_RES = _os.environ.get("XF_RES", _os.path.join(_ROOT, "reports", "xfield"))
_LAPS = _os.environ.get("F1_LAP_DATA", _os.path.join(_ROOT, "..", "F1_lap_data"))  # clone of the private lap-data repo
import numpy as np, pandas as pd
p = pd.read_csv(_RES + '/base__post_quali_preds.csv').merge(
    pd.read_parquet(_ROOT + '/data/cache/feats.parquet')[['raceId','date']].drop_duplicates(), on='raceId')
p = p.sort_values(['date','raceId'])
p['bucket'] = pd.cut(p['pred_order'], [0, 3, 6, 10, 15, 30], labels=False)
races = p['raceId'].drop_duplicates().tolist()
rows = []
for i, r in enumerate(races):
    g = p[p.raceId == r].copy()
    past = p[p.raceId.isin(races[max(0, i-40):i])]          # last 40 races as calibration set
    if i < 15:
        continue
    for b, gb in g.groupby('bucket'):
        cal = past[past.bucket == b]
        # signed residuals: separate lower and upper quantiles (asymmetric intervals)
        res = cal['order'] - cal['pred_order']
        lo, hi = np.quantile(res, 0.10), np.quantile(res, 0.90)
        n = len(res); adj = np.ceil((n + 1) * 0.9) / n         # finite-sample correction
        lo, hi = np.quantile(res, 1 - min(adj, 1)), np.quantile(res, min(adj, 1))
        g.loc[gb.index, 'c_lo'] = (gb['pred_order'] + lo).clip(1, None)
        g.loc[gb.index, 'c_hi'] = (gb['pred_order'] + hi).clip(None, len(g))
    rows.append(g)
d = pd.concat(rows)
for name, lo, hi in [('model simulation (q10-q90)', 'q10', 'q90'), ('conformal (Mondrian)', 'c_lo', 'c_hi')]:
    cov = ((d['order'] >= d[lo]) & (d['order'] <= d[hi]))
    print(f'{name:30s} coverage {cov.mean():.3f} (target 0.80)  mean width {(d[hi]-d[lo]+1).mean():.1f} places')
    print('   by predicted position:', d.assign(c=cov).groupby('bucket')['c'].mean().round(3).to_dict())
