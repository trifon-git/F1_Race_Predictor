import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_RES = _os.environ.get("XF_RES", _os.path.join(_ROOT, "reports", "xfield"))
_LAPS = _os.environ.get("F1_LAP_DATA", _os.path.join(_ROOT, "..", "F1_lap_data"))  # clone of the private lap-data repo
import sys, numpy as np, pandas as pd
sys.path.insert(0, _ROOT)
from f1predictor.backtest import race_metrics
from f1predictor.model import _zscore_by_race
simname = sys.argv[1] if len(sys.argv) > 1 else 'sim_temp_weekenddeg'
b = pd.read_csv(_RES + '/base__post_quali_preds.csv')
s = pd.read_csv(_RES + f'/{simname}__post_quali_preds.csv')[['raceId','driverId','exp_pos','p_win','p_podium','p_points','sim_pace']].rename(columns=lambda c: 's_'+c if c not in ('raceId','driverId') else c)
d = b.merge(s, on=['raceId','driverId'])
for w in [0.5, 1.0]:
    d['z'] = _zscore_by_race(d.score.to_numpy(), d.raceId.to_numpy()) + w * _zscore_by_race(-d.s_exp_pos.to_numpy(), d.raceId.to_numpy())
    rows = []
    for rid, g in d.groupby('raceId'):
        g = g.sample(frac=1, random_state=3).copy()
        g['pred_order'] = g.z.rank(ascending=False, method='first')
        # probabilities: average the two models' probabilities
        for c in ('p_win', 'p_podium'):
            g[c] = (g[c] + w * g['s_' + c]) / (1 + w)
        rows.append({'raceId': rid, 'method': 'model', **race_metrics(g)})
    m = pd.DataFrame(rows); m.to_csv(_RES + f'/blend{w}_{simname}__post_quali.csv', index=False)
    print('blend w', w, 'spearman %.4f winner %.3f podium %.3f logloss %.3f brier %.4f' % tuple(m[c].mean() for c in ['spearman','winner','podium_hits','winner_logloss','podium_brier']))
