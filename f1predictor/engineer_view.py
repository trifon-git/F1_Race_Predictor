"""Streamlit view of the race-engineer / strategist report.

Reports are JSON files in data/engineer/ made by experiments/bottomup/engineer.py from
lap-by-lap timing (kept in a private repo). Only derived numbers are stored here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ENG_DIR = Path(__file__).resolve().parent.parent / "data" / "engineer"
TEAM = lambda t: str(t).replace("-", " ").title()


def load_report(season: int, rnd: int) -> dict | None:
    f = ENG_DIR / f"{season}_{rnd:02d}.json"
    return json.loads(f.read_text()) if f.exists() else None


def render_engineer(season: int, rnd: int) -> None:
    rep = load_report(season, rnd)
    if rep is None:
        st.info("No timing report for this race yet. Reports are built after each weekend's practice, "
                "sprint and qualifying laps are available.")
        return
    R = rep["race"]
    st.caption(
        "Bottom-up view: every driver's race pace, tyre wear, pit loss and traffic are modelled from "
        "individual lap times, then the race is replayed thousands of times lap by lap. Strategy is "
        "picked by testing each tyre plan for each driver inside the simulation. In the 2022-26 "
        "backtest this simulator ranked finishers slightly less well than the main model "
        "(0.672 vs 0.681 rank correlation), so use it for the why and the strategy, and the "
        "Prediction tab for the order."
    )

    # ---------------------------------------------------------- circuit
    st.markdown(f"#### Circuit model · {R['laps']} laps")
    c = st.columns(6)
    c[0].metric("Pit-lane loss", f"{R['pit_loss_s']:.1f} s")
    c[1].metric("Safety car", f"{R['sc_race_share']:.0%} of races", help="Share of earlier races here with a safety car")
    c[2].metric("VSC", f"{R['vsc_race_share']:.0%} of races")
    c[3].metric("Dirty-air cost", f"{R['dirty_air_s']:.2f} s/lap", help="Lap time lost when < 1 s behind another car")
    c[4].metric("Pass chance / lap", f"{R['pass_prob_0_5s_faster']:.0%}",
                help="Chance a car 0.5 s/lap faster and 0.8 s behind is ahead one lap later "
                     f"({R['pass_prob_1s_faster']:.0%} when 1 s/lap faster)")
    if "overtaking_vs_average" in R:
        st.caption(f"Overtaking here: {R['overtaking_vs_average']:.2f}× the average circuit, for the same pace gap.")
    c[5].metric("New-tyre warm-up", f"{R['warmup_penalty_s']:+.2f} s",
                help="First flying lap on new tyres vs the next three (positive favours the overcut)")
    tyres = pd.DataFrame({
        "Compound": list(R["tyre_wear_s_per_lap"]),
        "Wear (s lost per lap of age)": list(R["tyre_wear_s_per_lap"].values()),
        "Pace vs soft (s/lap, new tyre)": [R["compound_offset_s"][k] for k in R["tyre_wear_s_per_lap"]],
    })
    st.dataframe(tyres, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in tyres.columns[1:]})
    st.caption(f"Estimated from {R['races_of_history_here']} earlier race(s) here, pulled toward the field-wide "
               f"average where history is thin. Fuel effect {R['fuel_s_per_lap']:+.3f} s per lap of race.")

    # --------------------------------------------------------- strategy
    st.markdown("#### Strategy options (ideal stop laps, clean air)")
    st.dataframe(pd.DataFrame([{
        "Plan": p["name"], "Stop laps": ", ".join(map(str, p["stops"])),
        "Tyres": " → ".join(p["compounds"]), "Slower than best (s)": p["time_delta_s"]} for p in rep["plans"]]),
        hide_index=True, width="stretch",
        column_config={"Slower than best (s)": st.column_config.NumberColumn(format="%.1f")})

    # ---------------------------------------------------------- drivers
    st.markdown("#### Driver by driver")
    actual = rep.get("actual", {})
    rows = []
    for d in rep["drivers"]:
        rows.append({
            "Pred": d["pred"], "Driver": d["driver"], "Team": TEAM(d["team"]), "Grid": d["grid"],
            "Actual": actual.get(d["driverId"]),
            "Win": d["p_win"], "Podium": d["p_podium"],
            "Likely range": f"P{d['pos_p10']:.0f}–P{d['pos_p90']:.0f}",
            "Race pace (s/lap)": d["pace_s"], "± pace": d["pace_sd_s"],
            "Best plan": d["best_plan"]["name"] + " · lap " + ", ".join(map(str, d["best_plan"]["stops"])),
            "Exp. pos on best plan": d["best_plan"]["exp_pos"],
            "Next best": (d["alt_plans"][0]["name"] + f" ({d['alt_plans'][0]['exp_pos']:.1f})") if d["alt_plans"] else "",
            "Pit loss (s)": d["pit_loss_s"], "Crew vs field (s)": d["team_pit_offset_s"],
            "Lane time vs median (s)": d["pit_lane_vs_median_s"], "Stationary (s)": d["stationary_s"],
            "Laps in dirty air": d["dirty_air_laps"],
            "Attack: car": d.get("overtake_attack", {}).get("car"), "Attack: driver": d.get("overtake_attack", {}).get("driver"),
            "Defence: car": d.get("overtake_defence", {}).get("car"), "Defence: driver": d.get("overtake_defence", {}).get("driver"),
            "Watch": " · ".join(d["flags"]),
        })
    df = pd.DataFrame(rows)
    if not actual:
        df = df.drop(columns="Actual")
    num = lambda f: st.column_config.NumberColumn(format=f)
    st.dataframe(df, hide_index=True, width="stretch", height=35 * (len(df) + 1) + 3, column_config={
        "Win": st.column_config.ProgressColumn("Win", format="percent", min_value=0, max_value=1),
        "Podium": st.column_config.ProgressColumn("Podium", format="percent", min_value=0, max_value=1),
        "Race pace (s/lap)": num("%+.2f"), "± pace": num("%.2f"), "Exp. pos on best plan": num("%.1f"),
        "Pit loss (s)": num("%.1f"), "Crew vs field (s)": num("%+.2f"), "Lane time vs median (s)": num("%+.2f"),
        "Stationary (s)": num("%.1f"), "Laps in dirty air": num("%.0f"),
        "Attack: car": num("%+.2f"), "Attack: driver": num("%+.2f"), "Defence: car": num("%+.2f"), "Defence: driver": num("%+.2f"),
    })
    st.caption("Race pace is fuel-, tyre- and traffic-corrected, relative to the field median (negative = faster). "
               "Pit loss = circuit pit-lane loss + the team's average extra/less time per stop over the last year. "
               "Lane time and stationary time come from OpenF1 pit data (2023+). "
               "Attack / defence are overtaking factors from every 'within 2 s' situation of the last two years, beyond "
               "what pace and gap explain, split into the car and the driver beyond his car (log-odds; +0.2 is about "
               "20% more passes made, or 20% fewer suffered). Shrunk toward 0 when data is thin.")

    # ------------------------------------------------------ pit battles
    st.markdown("#### Undercut / overcut between neighbours")
    pb = pd.DataFrame(rep["pit_battles"]).rename(columns={
        "attacker": "Attacker", "target": "Car ahead", "window_lap": "Window lap", "exp_gap_s": "Expected gap (s)",
        "undercut_max_gap_s": "Undercut closes up to (s)", "undercut_gain_3lap_s": "Gain if 3 laps earlier (s)",
        "pit_crew_diff_s": "Pit-crew edge (s)", "verdict": "Call"})
    pb = pb[["Attacker", "Car ahead", "Window lap", "Expected gap (s)", "Undercut closes up to (s)",
             "Gain if 3 laps earlier (s)", "Pit-crew edge (s)", "Call"]]
    st.dataframe(pb, hide_index=True, width="stretch",
                 column_config={c: num("%.2f") for c in pb.columns if "(s)" in c})
    st.caption("Undercut: the attacker stops earlier than the car ahead; one lap early works when the new-tyre lap minus the old-tyre lap "
               "(after warm-up), plus any pit-crew edge, beats the gap. 'Overcut better' means the old tyre is "
               "still quicker than a new one on its first lap.")

    # ------------------------------------------------------ one driver
    st.markdown("#### Pace sources for one driver")
    names = [d["driver"] for d in rep["drivers"]]
    who = st.selectbox("Driver", names, key="eng_driver")
    d = rep["drivers"][names.index(who)]
    src = {k: v for k, v in d["pace_sources_s"].items() if v is not None}
    st.bar_chart(pd.Series(src, name="s/lap vs field median"))
    st.caption("Each source as a gap to the field median. The forecast weights them by how well each predicted "
               "race pace in earlier races.")
    for f in d["flags"]:
        st.warning(f)
