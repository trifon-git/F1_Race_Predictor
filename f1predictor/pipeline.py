"""High-level API used by the CLI and the Streamlit app."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .data import F1Data, load_data
from .features import build_features
from .model import RacePredictor
from .weather import weather_table

log = logging.getLogger(__name__)


@dataclass
class Prediction:
    race: pd.Series
    mode: str
    table: pd.DataFrame          # one row per driver, sorted by predicted finish
    weather: dict
    trained_on: int              # number of races in the training set
    model: RacePredictor


def find_race(data: F1Data, season: int | None = None, rnd: int | None = None) -> pd.Series:
    if season is None:
        race = data.next_race()
        if race is None:
            raise ValueError("No upcoming race in the schedule; pass a season and round.")
        return race
    m = data.races[(data.races["season"] == season) & (data.races["round"] == (rnd or 1))]
    if m.empty:
        raise ValueError(f"No race found for {season} round {rnd}")
    return m.iloc[0]


def predict_race(data: F1Data | None = None, season: int | None = None, rnd: int | None = None,
                 mode: str = "auto", fetch_weather: bool = True, n_sims: int = 20000) -> Prediction:
    """Predict a race. Defaults to the next race on the calendar.

    mode: "post_quali" (uses qualifying + grid), "pre_quali" (form + practice
    only) or "auto" (post_quali when qualifying results exist).
    For a race that has already happened the model is trained only on earlier
    races, so the output is a genuine out-of-sample prediction you can compare
    with the actual result.
    """
    data = data or load_data()
    race = find_race(data, season, rnd)
    has_quali = (data.quali["raceId"] == race["raceId"]).any()
    if mode == "auto":
        mode = "post_quali" if has_quali else "pre_quali"
    if mode == "post_quali" and not has_quali:
        raise ValueError("Qualifying hasn't happened for this race yet; use mode='pre_quali'.")

    done = set(data.results["raceId"])
    upcoming = [] if race["raceId"] in done else [race["raceId"]]
    wx = weather_table(data.completed_races, upcoming=race if upcoming else None, fetch=fetch_weather)
    feats = build_features(data, weather=wx, upcoming=upcoming)

    train = feats[(feats["date"] < race["date"]) & feats["order"].notna()]
    model = RacePredictor(mode=mode).fit(train)
    target = feats[feats["raceId"] == race["raceId"]]
    pred = model.predict(target, n_sims=n_sims)

    names = data.driver_names()
    pred["driver"] = pred["driverId"].map(names).fillna(pred["driverId"])
    cols = ["pred_order", "driver", "constructorId", "p_win", "p_podium", "p_points", "exp_pos"]
    if mode == "post_quali":
        grid = data.grid[data.grid["raceId"] == race["raceId"]].set_index("driverId")["gridPos"]
        pred["grid"] = pred["driverId"].map(grid)
        cols.insert(3, "grid")
    if pred["order"].notna().any():
        pred["actual"] = pred["order"].astype("Int64")
        cols.append("actual")
    table = pred[cols + ["driverId"]].rename(columns={"constructorId": "team"})

    w = {}
    if race["raceId"] in wx.index:
        w = {k: v for k, v in wx.loc[race["raceId"]].to_dict().items() if pd.notna(v)}
    return Prediction(race=race, mode=mode, table=table.reset_index(drop=True), weather=w,
                      trained_on=train["raceId"].nunique(), model=model)
