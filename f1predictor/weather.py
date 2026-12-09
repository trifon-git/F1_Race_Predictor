"""Race-day weather from Open-Meteo (free, no API key).

* Past races: ERA5-based historical archive (archive-api.open-meteo.com)
* Upcoming race: 16-day forecast (api.open-meteo.com)

We summarise the hourly data over the race window (start time to +2 h, UTC):
total rain (mm), number of hours with >= 0.1 mm, mean air temperature and
mean wind speed. Historical values are cached in data/weather_history.csv so
they are fetched only once.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = "precipitation,temperature_2m,wind_speed_10m"
RACE_HOURS = 2
COLUMNS = ["raceId", "rain_mm", "rain_hours", "air_temp", "wind_kmh", "rain_prob", "source"]
_session = requests.Session()
_session.headers["User-Agent"] = "f1-race-predictor"


def race_start_utc(race: pd.Series) -> pd.Timestamp:
    t = race.get("time")
    if not isinstance(t, str) or ":" not in t:
        t = "14:00"  # F1DB times are UTC; unknown (None/NaN) -> typical afternoon start
    return pd.Timestamp(f"{pd.Timestamp(race['date']).date()} {t}", tz="UTC")


def summarise_hourly(hourly: dict, start: pd.Timestamp) -> dict:
    """Aggregate Open-Meteo `hourly` arrays over the race window."""
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    end = start + pd.Timedelta(hours=RACE_HOURS)
    w = df[(df["time"] >= start.floor("h")) & (df["time"] <= end)]
    if w.empty or w["precipitation"].isna().all():
        return {}
    out = {
        "rain_mm": float(w["precipitation"].sum()),
        "rain_hours": float((w["precipitation"] >= 0.1).sum()),
        "air_temp": float(w["temperature_2m"].mean()),
        "wind_kmh": float(w["wind_speed_10m"].mean()),
    }
    if "precipitation_probability" in w:
        out["rain_prob"] = float(w["precipitation_probability"].max())
    return out


def _get(url: str, params: dict, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            log.warning("weather request failed (%s), retrying", e)
            time.sleep(2 * (attempt + 1))
    return {}


def fetch_historical(race: pd.Series) -> dict:
    start = race_start_utc(race)
    day = start.date().isoformat()
    js = _get(ARCHIVE_URL, {
        "latitude": race["lat"], "longitude": race["lon"], "start_date": day,
        "end_date": (start + pd.Timedelta(hours=RACE_HOURS)).date().isoformat(),
        "hourly": HOURLY, "timezone": "UTC",
    })
    return summarise_hourly(js.get("hourly", {}), start) if js.get("hourly") else {}


def fetch_forecast(race: pd.Series) -> dict:
    """Forecast for an upcoming race (only available ~16 days ahead)."""
    start = race_start_utc(race)
    if start - pd.Timestamp.now(tz="UTC") > pd.Timedelta(days=15):
        return {}
    js = _get(FORECAST_URL, {
        "latitude": race["lat"], "longitude": race["lon"],
        "start_date": start.date().isoformat(),
        "end_date": (start + pd.Timedelta(hours=RACE_HOURS)).date().isoformat(),
        "hourly": HOURLY + ",precipitation_probability", "timezone": "UTC",
    })
    return summarise_hourly(js.get("hourly", {}), start) if js.get("hourly") else {}


def load_history() -> pd.DataFrame:
    if config.WEATHER_CSV.exists():
        return pd.read_csv(config.WEATHER_CSV)
    return pd.DataFrame(columns=COLUMNS)


def update_history(races: pd.DataFrame, max_requests: int = 1000) -> pd.DataFrame:
    """Fetch archive weather for completed races that are not cached yet.

    Failures (e.g. no network) are logged and skipped: the model treats missing
    weather as unknown rather than failing.
    """
    hist = load_history()
    have = set(hist["raceId"])
    # ERA5 archive lags real time by a few days
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=6)
    todo = races[(~races["raceId"].isin(have)) & (races["date"] < cutoff)]
    new = []
    for i, (_, race) in enumerate(todo.iterrows()):
        if i >= max_requests:
            break
        try:
            w = fetch_historical(race)
        except Exception as e:  # network blocked/offline
            log.warning("Weather unavailable (%s); continuing without it", e)
            break
        if w:
            new.append({"raceId": race["raceId"], **w, "source": "archive"})
        time.sleep(0.15)  # stay well inside the free tier
    if new:
        hist = pd.concat([hist, pd.DataFrame(new)], ignore_index=True)
        hist = hist.reindex(columns=COLUMNS).sort_values("raceId")
        for c in COLUMNS[1:-1]:
            hist[c] = pd.to_numeric(hist[c], errors="coerce")
        hist.to_csv(config.WEATHER_CSV, index=False, float_format="%.2f")
        log.info("Cached weather for %d new races", len(new))
    return hist


def weather_table(races: pd.DataFrame, upcoming: pd.Series | None = None,
                  fetch: bool = True) -> pd.DataFrame:
    """Weather indexed by raceId for feature building (+ forecast for `upcoming`)."""
    hist = update_history(races) if fetch else load_history()
    tbl = hist.set_index("raceId")
    if upcoming is not None and fetch:
        try:
            fc = fetch_forecast(upcoming)
        except Exception as e:
            log.warning("Forecast unavailable: %s", e)
            fc = {}
        if fc:
            tbl.loc[upcoming["raceId"], list(fc) + ["source"]] = [*fc.values(), "forecast"]
    for c in ("rain_mm", "rain_hours", "air_temp", "wind_kmh"):
        tbl[c] = pd.to_numeric(tbl[c], errors="coerce")
    return tbl
