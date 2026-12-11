"""Run the lap-level decomposition on every race and sprint and cache it."""
import os, sys, glob, pickle, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LAPS = os.environ.get("F1_LAP_DATA", os.path.join(ROOT, "..", "f1_lap_data"))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
from f1predictor.data import load_data
from timing import load_laps, analyse_all
D = load_data()
t = time.time()
LP = load_laps(sorted(glob.glob(LAPS + "/data/laps/laps_*.parquet")), D.races, D.drivers, D.results)
print("laps", len(LP), "unmapped names", LP.FullName.nunique() - LP.driverId.nunique(), flush=True)
LP.to_parquet(ROOT + "/data/cache/laps_mapped.parquet")
A = analyse_all(LP, D.results)
print("sessions", len(A), round(time.time() - t), "s")
pickle.dump(A, open(ROOT + "/data/cache/timing_sessions.pkl", "wb"))
