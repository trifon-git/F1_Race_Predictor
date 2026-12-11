"""Leakage check: predictions for a race must not change when every session on or after
race day (the race itself and everything later) is deleted from the timing data."""
import sys; sys.argv = ["x", "none"]
exec(open(__file__.replace("leakage_check.py", "run_backtest.py")).read().split("if __name__")[0])
import predict as P
races = pd.read_csv(ROOT + "/reports/backtest_post_quali_races.csv").query("method=='model'").raceId.tolist()
full = dict(A)
KP_full = KP.copy()
for rid in races[::23]:
    date = RACES.loc[rid, "date"]
    a = predict_race(rid, n_sims=300, sd_mult=0.6, seed=3).set_index("driverId")["exp_pos"]
    # wipe everything dated on/after race day except this weekend's sprint (it runs before the race)
    cut = {k: v for k, v in full.items() if v["date"] < date or k == (rid, "Sprint")}
    A.clear(); A.update(cut); _cp.clear(); _lr.clear(); _rows.clear()
    KP2 = kalman_priors(A, F).set_index(["raceId", "driverId"]); KP.loc[KP2.index, :] = KP2
    b = predict_race(rid, n_sims=300, sd_mult=0.6, seed=3).set_index("driverId")["exp_pos"]
    A.clear(); A.update(full); _cp.clear(); _lr.clear(); _rows.clear(); KP.loc[:, :] = KP_full
    print(rid, RACES.loc[rid, "name"], "max |diff| =", float((a - b).abs().max()), flush=True)
