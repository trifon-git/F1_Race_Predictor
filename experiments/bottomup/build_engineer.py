"""Write the engineer report for every race from 2022 on (needs the lap-data cache)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import engineer as E
R = E.RB.RACES
races = R[(R.season >= int(sys.argv[1]) if len(sys.argv) > 1 else R.season >= 2022) & (R.date <= E.RB.F.date.max())]
for rid, r in races.sort_values("date").iterrows():
    path = os.path.join(E.RB.ROOT, "data", "engineer", f"{r.season}_{r['round']:02d}.json")
    try:
        json.dump(E.build(int(r.season), int(r["round"])), open(path, "w"), separators=(",", ":"), default=float)
        print("ok", r.season, r["round"], flush=True)
    except Exception as e:
        print("fail", r.season, r["round"], repr(e)[:200], flush=True)
