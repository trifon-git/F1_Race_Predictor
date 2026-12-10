import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_RES = _os.environ.get("XF_RES", _os.path.join(_ROOT, "reports", "xfield"))
_LAPS = _os.environ.get("F1_LAP_DATA", _os.path.join(_ROOT, "..", "F1_lap_data"))  # clone of the private lap-data repo
import sys, time, functools, pandas as pd
sys.path.insert(0, _ROOT); sys.path.insert(0, _os.path.join(_ROOT, 'experiments'))
from f1predictor.backtest import run_backtest
from ratings import RATING_FEATURES
from xfield import XPredictor
name, mode = sys.argv[1], sys.argv[2]
V = {
 'base': {},
 'ratings_all': dict(extra=RATING_FEATURES),
 'ratings_elo': dict(extra=['elo_d', 'elo_c']),
 'ratings_wl': dict(extra=['wl_mu', 'wl_d', 'wl_c', 'wl_sigma']),
 'ratings_kalman': dict(extra=['kfq_tot', 'kfq_d', 'kfq_c', 'kfq_sd', 'kfr_tot', 'kfr_d', 'kfr_c', 'kfr_sd']),
 'plrank': dict(linear='plrank'),
 'lambdamart': dict(tree='lambdamart'),
 'stack': dict(stack=True),
 'hazard': dict(hazard=True),
}
f = pd.read_parquet(_ROOT + '/data/cache/feats_ratings.parquet')
t = time.time()
m, p = run_backtest(f, [2022, 2023, 2024, 2025, 2026], mode, make_model=functools.partial(XPredictor, **V[name]))
m.to_csv(_RES + f'/{name}__{mode}.csv', index=False)
p[['raceId','season','driverId','pred_order','order','position','p_win','p_podium','p_points','exp_pos','score','q10','q90']].to_csv(_RES + f'/{name}__{mode}_preds.csv', index=False)
mm = m[m.method == 'model']
print(name, mode, round(time.time()-t), 'spearman %.4f winner %.3f podium %.3f logloss %.3f brier %.4f' % tuple(mm[c].mean() for c in ['spearman','winner','podium_hits','winner_logloss','podium_brier']), flush=True)
