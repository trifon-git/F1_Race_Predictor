"""Usage: python experiments/hybrid_comparison.py post_quali  (after racebert_oof_scores.py).
Compares hybrids of RaceBERT and the ensemble on 2022-2026, each season predicted from earlier seasons only."""
import sys, pandas as pd, numpy as np, lightgbm as lgb
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from f1predictor.model import GBM_PARAMS, MONOTONE_UP, _zscore_by_race, _sample_weights, fit_temperature
from f1predictor.features import POST_QUALI, PRE_QUALI
from f1predictor.backtest import race_metrics
mode = sys.argv[1]
FEATS = POST_QUALI if mode == 'post_quali' else PRE_QUALI
o = pd.read_parquet(f'data/cache/oof_{mode}.parquet').reset_index(drop=True)
EMB = [c for c in o if c.startswith('emb')]
Z = ['z_ridge', 'z_gbm', 'z_prior', 'z_bert']

def pl_nll(w, df):
    s = df[Z].to_numpy() @ w
    tot = 0
    for _, idx in df.groupby('raceId').indices.items():
        sc = s[idx]; od = df['order'].to_numpy()[idx]; fin = df['position'].notna().to_numpy()[idx]
        sc, od = sc[fin], od[fin]; srt = np.argsort(od); rem = np.ones(len(sc), bool)
        for k in range(min(5, len(sc))):
            m = sc[rem].max(); tot -= sc[srt[k]] - (m + np.log(np.exp(sc[rem] - m).sum())); rem[srt[k]] = False
    return tot

def gbm(train, test, feats):
    mono = [1 if c in MONOTONE_UP else 0 for c in feats]
    g = lgb.LGBMRegressor(**GBM_PARAMS, random_state=7, monotone_constraints=mono)
    g.fit(train[feats], train['order'], sample_weight=_sample_weights(train, int(train.season.max())))
    return _zscore_by_race(-g.predict(test[feats]), test.raceId.to_numpy())

rows = []
for S in range(2022, 2027):
    tr, te = o[o.season < S], o[o.season == S].sample(frac=1, random_state=S).copy()
    sc = {}
    sc['current (fixed blend)'] = te.z_ridge + te.z_gbm + 0.5 * te.z_prior
    sc['RaceBERT'] = te.z_bert
    sc['simple 50/50 hybrid'] = te.z_bert + (te.z_ridge + te.z_gbm + 0.5 * te.z_prior) / 2
    w = minimize(pl_nll, np.array([1, 1, .5, .5]), args=(tr,), method='Nelder-Mead', options={'maxiter': 400}).x
    sc['B: learned stacker'] = te[Z].to_numpy() @ w
    print(S, 'stacker weights', dict(zip(Z, w.round(2))), flush=True)
    gA0 = gbm(tr, te, FEATS); gA = gbm(tr, te, FEATS + ['z_bert'])
    sc['A0: control (GBM refit, no BERT)'] = te.z_ridge + gA0 + 0.5 * te.z_prior
    sc['A: BERT score as GBM feature'] = te.z_ridge + gA + 0.5 * te.z_prior
    pca = PCA(8).fit(tr[EMB]); trp, tep = tr.copy(), te.copy()
    for k in range(8): trp[f'pc{k}'] = pca.transform(tr[EMB])[:, k]; tep[f'pc{k}'] = pca.transform(te[EMB])[:, k]
    gC = gbm(trp, tep, FEATS + [f'pc{k}' for k in range(8)])
    sc['C: BERT embeddings as GBM features'] = te.z_ridge + gC + 0.5 * te.z_prior
    for name, s in sc.items():
        d = te.assign(s=np.asarray(s)); d['po'] = d.groupby('raceId')['s'].rank(ascending=False, method='first')
        for _, g in d.groupby('raceId'): rows.append({'method': name, 'season': S, **race_metrics(g, 'po')})
r = pd.DataFrame(rows); r.to_csv(f'data/cache/hyb_{mode}.csv', index=False)
pd.set_option('display.width', 250)
print(r.groupby('method')[['spearman','mae','winner','podium_hits','top10_hits']].mean().round(3).sort_values('spearman', ascending=False).to_string())
print(r.groupby(['season','method']).spearman.mean().unstack().round(3).to_string())
