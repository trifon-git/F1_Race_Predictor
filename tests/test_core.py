"""Offline tests: synthetic seasons, no network needed.   python -m pytest -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1predictor.backtest import race_metrics
from f1predictor.data import F1Data, _hhmm, _lap_seconds
from f1predictor.features import POST_QUALI, PRE_QUALI, build_features
from f1predictor.model import RacePredictor, simulate
from f1predictor.weather import race_start_utc, summarise_hourly

N_DRIVERS = 10


def synthetic_data(seasons=(2019, 2020, 2021, 2022), rounds=10, seed=0) -> F1Data:
    """Drivers with a fixed hidden skill; quali and race results are noisy views of it."""
    rng = np.random.default_rng(seed)
    drivers = [f"d{i}" for i in range(N_DRIVERS)]
    skill = np.linspace(0, 3, N_DRIVERS)  # d0 best
    races, results, quali, grid, practice = [], [], [], [], []
    rid = 0
    for s in seasons:
        for r in range(1, rounds + 1):
            rid += 1
            races.append(dict(raceId=rid, season=s, round=r, date=pd.Timestamp(f"{s}-03-01") + pd.Timedelta(weeks=2 * r),
                              time="14:00", grandPrixId=f"gp{r}", name=f"GP {r}", circuitId=f"c{r}",
                              circuitType="RACE", direction=None, courseLength=5.0, turns=15, laps=55,
                              qualifyingDate="", hasSprint=False, circuitName=f"Circuit {r}", place="",
                              country="", lat=0.0, lon=0.0))
            q = np.argsort(skill + rng.normal(0, 0.5, N_DRIVERS))
            fin = np.argsort(skill + rng.normal(0, 0.8, N_DRIVERS))
            for pos, i in enumerate(q):
                quali.append(dict(raceId=rid, driverId=drivers[i], constructorId=f"t{i // 2}", qPos=pos + 1,
                                  qBest=90 + skill[i] * 0.3 + rng.normal(0, 0.05)))
                grid.append(dict(raceId=rid, driverId=drivers[i], gridPos=pos + 1, gridPenalty=None))
                practice.append(dict(raceId=rid, session=1, driverId=drivers[i], fpPos=pos + 1,
                                     fpTime=91 + skill[i] * 0.3, fpLaps=25))
            for pos, i in enumerate(fin):
                results.append(dict(raceId=rid, driverId=drivers[i], constructorId=f"t{i // 2}", engine=None,
                                    order=pos + 1, positionText=str(pos + 1), position=pos + 1,
                                    grid=int(np.where(q == i)[0][0]) + 1, pitlaneStart=False, laps=55,
                                    points=float(max(0, 10 - pos)), reasonRetired=None))
    entrants = pd.DataFrame([dict(season=s, constructorId=f"t{i // 2}", engine=None, driverId=d, rounds=None,
                                  testDriver=False) for s in seasons for i, d in enumerate(drivers)])
    return F1Data(races=pd.DataFrame(races), results=pd.DataFrame(results), quali=pd.DataFrame(quali),
                  grid=pd.DataFrame(grid), practice=pd.DataFrame(practice),
                  sprint=pd.DataFrame(columns=["raceId", "driverId", "sprintOrder", "sprintPos"]),
                  entrants=entrants, circuits=pd.DataFrame(),
                  drivers=pd.DataFrame({"driverId": drivers, "driverName": drivers}))


@pytest.fixture(scope="module")
def data():
    return synthetic_data()


@pytest.fixture(scope="module")
def feats(data):
    return build_features(data)


def test_parsers():
    assert _lap_seconds("1:24.892") == pytest.approx(84.892)
    assert _lap_seconds(None) is None
    assert _hhmm(840) == "14:00"   # YAML 1.1 sexagesimal
    assert _hhmm("05:00") == "05:00"


def test_features_have_no_leakage(data, feats):
    assert set(POST_QUALI) <= set(feats.columns)
    first = feats[feats["raceId"] == 1]
    # nothing is known about drivers before their first race
    assert first["d_finish_s"].isna().all()
    assert (first["d_starts"] == 0).all()
    # form features for race k must not change if race k's own result changes
    d2 = synthetic_data()
    d2.results.loc[d2.results["raceId"] == 5, "order"] = d2.results.loc[d2.results["raceId"] == 5, "order"].to_numpy()[::-1]
    f2 = build_features(d2)
    cols = [c for c in PRE_QUALI if c.startswith(("d_", "c_"))]
    pd.testing.assert_frame_equal(feats.loc[feats.raceId <= 5, cols].reset_index(drop=True),
                                  f2.loc[f2.raceId <= 5, cols].reset_index(drop=True))


def test_upcoming_race_rows(data):
    d = synthetic_data()
    last = d.races["raceId"].max()
    d.results = d.results[d.results["raceId"] != last]
    d.quali = d.quali[d.quali["raceId"] != last]
    f = build_features(d, upcoming=[last])
    up = f[f["raceId"] == last]
    assert len(up) == N_DRIVERS and up["order"].isna().all()


@pytest.mark.parametrize("mode", ["post_quali", "pre_quali"])
def test_model_learns_skill(feats, mode):
    train = feats[feats["season"] < 2022]
    test = feats[feats["season"] == 2022]
    model = RacePredictor(mode=mode).fit(train)
    pred = model.predict(test, n_sims=2000)
    rho = np.mean([race_metrics(g)["spearman"] for _, g in pred.groupby("raceId")])
    assert rho > 0.6
    for _, g in pred.groupby("raceId"):
        assert g["p_win"].sum() == pytest.approx(1, abs=0.02)
        assert g["p_podium"].sum() == pytest.approx(3, abs=0.1)
        assert (g["p_win"] <= g["p_podium"] + 1e-9).all()


def test_simulate_basics():
    p = simulate(np.array([3.0, 0.0, -3.0]), n_sims=5000)
    assert p["p_win"].iloc[0] > 0.9
    assert p["p_podium"].sum() == pytest.approx(3)
    p2 = simulate(np.array([3.0, 0.0, -3.0]), p_dnf=np.array([0.5, 0, 0]), n_sims=5000)
    assert p2["p_win"].iloc[0] < 0.55


def test_weather_summary():
    race = pd.Series({"date": pd.Timestamp("2025-07-06"), "time": "14:00"})
    start = race_start_utc(race)
    hourly = {
        "time": [f"2025-07-06T{h:02d}:00" for h in range(24)],
        "precipitation": [0.0] * 14 + [1.0, 2.0, 0.5] + [0.0] * 7,
        "temperature_2m": [20.0] * 24,
        "wind_speed_10m": [10.0] * 24,
    }
    w = summarise_hourly(hourly, start)
    assert w["rain_mm"] == pytest.approx(3.5)
    assert w["rain_hours"] == 3
    assert w["air_temp"] == pytest.approx(20)


def test_race_start_handles_missing_time():
    for t in (None, float("nan"), ""):
        start = race_start_utc(pd.Series({"date": pd.Timestamp("2014-03-16"), "time": t}))
        assert start == pd.Timestamp("2014-03-16 14:00", tz="UTC")


def test_racebert_learns_skill(feats):
    torch = pytest.importorskip("torch")
    from f1predictor.bert import BertConfig, BertRacePredictor
    cfg = BertConfig(n_seeds=1, pretrain_epochs=3, finetune_epochs=15, early_stop_races=0)
    train = feats[feats["season"] < 2022]
    test = feats[feats["season"] == 2022]
    model = BertRacePredictor(mode="post_quali", cfg=cfg).fit(train)
    pred = model.predict(test, n_sims=1000)
    rho = np.mean([race_metrics(g)["spearman"] for _, g in pred.groupby("raceId")])
    assert rho > 0.5
