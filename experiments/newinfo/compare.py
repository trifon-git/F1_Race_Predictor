"""Paired bootstrap over races: each variant vs base, same mode."""
import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
_RES = _os.environ.get("XF_RES", _os.path.join(_ROOT, "reports", "newinfo"))
_LAPS = _os.environ.get("F1_LAP_DATA", _os.path.join(_ROOT, "..", "F1_lap_data"))  # clone of the private lap-data repo
import sys, glob, os, numpy as np, pandas as pd
mode = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else 'base'
B = 10000; rng = np.random.default_rng(0)
ref = pd.read_csv(_RES + f'/{base}__{mode}.csv'); ref = ref[ref.method == 'model'].set_index('raceId')
rows = []
for f in sorted(glob.glob(_RES + f'/*__{mode}.csv')):
    name = os.path.basename(f).split('__')[0]
    m = pd.read_csv(f); m = m[m.method == 'model'].set_index('raceId')
    common = ref.index.intersection(m.index)
    r = {'variant': name, 'races': len(common)}
    for c in ['spearman', 'winner', 'podium_hits', 'winner_logloss', 'podium_brier']:
        d = (m.loc[common, c] - ref.loc[common, c]).to_numpy()
        idx = rng.integers(0, len(d), (B, len(d)))
        bs = d[idx].mean(1)
        r[c] = m.loc[common, c].mean()
        r[f'd_{c}'] = d.mean()
        r[f'ci_{c}'] = f'[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
        better = bs < 0 if c in ('winner_logloss', 'podium_brier') else bs > 0
        r[f'p_{c}'] = 1 - better.mean()     # one-sided p that variant is not better
    rows.append(r)
t = pd.DataFrame(rows).sort_values('spearman', ascending=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 50)
print(t[['variant','races','spearman','d_spearman','ci_spearman','p_spearman','winner','d_winner','ci_winner','winner_logloss','d_winner_logloss','p_winner_logloss','podium_brier','p_podium_brier']].round(4).to_string(index=False))
t.to_csv(_RES + f'/compare_{mode}.csv', index=False)
