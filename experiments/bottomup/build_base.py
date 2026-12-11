import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from f1predictor.data import load_data
from f1predictor.features import build_features
from f1predictor.weather import weather_table
D = load_data()
wx = weather_table(D.completed_races, fetch=False)
f = build_features(D, weather=wx)
f.to_parquet(ROOT + "/data/cache/feats.parquet")
print(f.shape, f.season.min(), f.season.max(), f[f.season>=2022].raceId.nunique())
