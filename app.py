"""Streamlit front end:  streamlit run app.py"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from f1predictor.data import load_data
from f1predictor.pipeline import predict_race

st.set_page_config(page_title="F1 Race Predictor", page_icon="🏁", layout="wide")
REPORTS = Path(__file__).parent / "reports"


@st.cache_resource(ttl=3600, show_spinner="Loading F1 data…")
def get_data(refresh_token: int):
    return load_data(update=refresh_token > 0)


@st.cache_data(ttl=3600, show_spinner="Training model and simulating the race…")
def get_prediction(_data, commit: str, season: int, rnd: int, mode: str, weather: bool):
    p = predict_race(_data, season, rnd, mode, fetch_weather=weather)
    return p.race, p.mode, p.table, p.weather, p.trained_on, p.model.feature_importance()


if "refresh" not in st.session_state:
    st.session_state.refresh = 0

data = get_data(st.session_state.refresh)

st.title("🏁 F1 Race Predictor")
st.caption(
    "Gradient-boosted + linear ensemble trained on every race since 2014 "
    "(F1DB results, qualifying, practice, sprints) with Open-Meteo race-day weather. "
    "Probabilities come from 20,000 simulated races."
)

# ------------------------------------------------------------------ sidebar
races = data.races.copy()
nxt = data.next_race()
with st.sidebar:
    st.header("Race")
    seasons = sorted(races["season"].unique(), reverse=True)
    default_season = int(nxt["season"]) if nxt is not None else int(seasons[0])
    season = st.selectbox("Season", seasons, index=seasons.index(default_season))
    sr = races[races["season"] == season]
    labels = [f"R{r.round} · {r.name.replace('Formula 1 ', '')}" for r in sr.itertuples()]
    default_idx = 0
    if nxt is not None and nxt["season"] == season:
        default_idx = int((sr["round"] == nxt["round"]).to_numpy().argmax())
    choice = st.selectbox("Grand Prix", range(len(sr)), index=default_idx, format_func=lambda i: labels[i])
    race = sr.iloc[choice]
    has_quali = (data.quali["raceId"] == race["raceId"]).any()
    modes = ["post_quali", "pre_quali"] if has_quali else ["pre_quali"]
    mode = st.radio("Prediction stage", modes,
                    format_func=lambda m: "After qualifying" if m == "post_quali" else "Before qualifying")
    use_weather = st.checkbox("Use weather (Open-Meteo)", value=True)
    if st.button("🔄 Pull latest data"):
        st.session_state.refresh += 1
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    st.caption(f"F1DB snapshot {data.commit[:8]}")

tab_pred, tab_eng, tab_acc = st.tabs(["Prediction", "Race engineer", "Backtest accuracy"])

# --------------------------------------------------------------- prediction
with tab_pred:
    try:
        race_s, mode_used, table, weather, trained_on, importance = get_prediction(
            data, data.commit, int(race["season"]), int(race["round"]), mode, use_weather)
    except Exception as e:  # surface data problems instead of crashing the app
        st.error(f"Couldn't produce a prediction: {e}")
        st.stop()

    st.subheader(f"{race_s['name']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Date", str(pd.Timestamp(race_s["date"]).date()))
    c2.metric("Circuit", race_s["circuitName"] or race_s["circuitId"])
    c3.metric("Stage", "After qualifying" if mode_used == "post_quali" else "Before qualifying")
    c4.metric("Training races", trained_on)

    if weather:
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Rain in race window", f"{weather.get('rain_mm', 0):.1f} mm")
        if "rain_prob" in weather:
            w2.metric("Max rain probability", f"{weather['rain_prob']:.0f}%")
        if "air_temp" in weather:
            w3.metric("Air temp", f"{weather['air_temp']:.0f} °C")
        if "wind_kmh" in weather:
            w4.metric("Wind", f"{weather['wind_kmh']:.0f} km/h")
        st.caption(f"Weather source: {weather.get('source', 'archive')}")
    elif use_weather:
        st.caption("No weather available for this race yet (forecasts start ~15 days out).")

    show = table.drop(columns="driverId").rename(columns={
        "pred_order": "Pred", "driver": "Driver", "team": "Team", "grid": "Grid",
        "p_win": "Win", "p_podium": "Podium", "p_points": "Points", "exp_pos": "Exp. pos",
        "actual": "Actual",
    })
    st.dataframe(
        show, hide_index=True, width="stretch", height=35 * (len(show) + 1) + 3,
        column_config={
            "Win": st.column_config.ProgressColumn("Win", format="percent", min_value=0, max_value=1),
            "Podium": st.column_config.ProgressColumn("Podium", format="percent", min_value=0, max_value=1),
            "Points": st.column_config.ProgressColumn("Points", format="percent", min_value=0, max_value=1),
            "Exp. pos": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    if "actual" in table:
        from f1predictor.backtest import race_metrics
        m = race_metrics(table.rename(columns={"actual": "order"}).assign(
            order=lambda d: d["order"].astype(float)))
        st.info(
            f"This race has already happened; the model was trained only on earlier races. "
            f"Rank correlation {m['spearman']:.2f} · mean position error {m['mae']:.1f} · "
            f"podium hits {m['podium_hits'] * 3:.0f}/3 · top-10 hits {m['top10_hits'] * 10:.0f}/10"
        )
    with st.expander("What drives the model"):
        st.bar_chart(importance.head(15))

# ----------------------------------------------------------- race engineer
with tab_eng:
    from f1predictor.engineer_view import render_engineer
    render_engineer(int(race["season"]), int(race["round"]))

# ---------------------------------------------------------------- accuracy
with tab_acc:
    st.write(
        "Walk-forward backtest: every race of 2022–2026 was predicted by a model trained "
        "only on the races before it, then compared with the real result and with simple baselines."
    )
    for m, label in (("post_quali", "After qualifying"), ("pre_quali", "Before qualifying")):
        f = REPORTS / f"backtest_{m}_summary.csv"
        if f.exists():
            st.markdown(f"**{label}**")
            st.dataframe(pd.read_csv(f).rename(columns={
                "method": "Method", "races": "Races", "spearman": "Rank corr.", "mae": "Mean pos. error",
                "winner": "Winner hit", "podium_hits": "Podium hits", "top10_hits": "Top-10 hits",
                "winner_logloss": "Winner log-loss", "podium_brier": "Podium Brier",
            }), hide_index=True, width="stretch")
    if not (REPORTS / "backtest_post_quali_summary.csv").exists():
        st.info("Run `python -m f1predictor backtest` to generate the accuracy report.")
