"""Usage: python experiments/racebert_oof_scores.py post_quali  (needs data/cache/features.parquet:
  python -c "from f1predictor.data import load_data; from f1predictor.features import build_features; build_features(load_data()).to_parquet('data/cache/features.parquet')")
Trains Ridge, LightGBM and RaceBERT on seasons before each season 2017-2026 and saves out-of-sample scores."""
import sys, time, pandas as pd, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from f1predictor.bert import RaceBERT, BertConfig
from f1predictor.model import RacePredictor, _zscore_by_race, prior_strength
mode = sys.argv[1]
f = pd.read_parquet('data/cache/features.parquet').dropna(subset=['order']).reset_index(drop=True)
parts = []
for s in range(2017, 2027):
    t = time.time()
    tr, te = f[f.season < s], f[f.season == s].copy()
    rp = RacePredictor(mode=mode); ridge, gbm = rp._fit_models(tr)
    X = te[rp.features]; rid = te.raceId.to_numpy()
    te['z_ridge'] = _zscore_by_race(-ridge.predict(X), rid)
    te['z_gbm'] = _zscore_by_race(-gbm.predict(X), rid)
    te['z_prior'] = _zscore_by_race(prior_strength(te, mode), rid)
    bert = RaceBERT(rp.features, BertConfig()).fit(tr)
    te['z_bert'] = _zscore_by_race(bert.predict(te), rid)
    emb = bert.embed(te)
    for k in range(emb.shape[1]): te[f'emb{k}'] = emb[:, k]
    parts.append(te); print(s, f'{time.time()-t:.0f}s', flush=True)
pd.concat(parts).to_parquet(f'data/cache/oof_{mode}.parquet')
