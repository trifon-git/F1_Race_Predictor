"""Historical F1 data from the open F1DB project (https://github.com/f1db/f1db).

F1DB is a community-maintained, MIT/CC-BY licensed database that is updated
within hours of every session. It contains the full schedule (including the
next season), race results, starting grids, qualifying, sprint and free
practice classifications with lap times. We keep a sparse, shallow git checkout
of the YAML sources and parse it into flat pandas tables cached as parquet.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from . import config

log = logging.getLogger(__name__)

try:  # libyaml is ~10x faster
    _Loader = yaml.CSafeLoader
except AttributeError:  # pragma: no cover
    _Loader = yaml.SafeLoader

TABLES = ("races", "results", "quali", "grid", "practice", "sprint", "entrants", "circuits", "drivers")


# --------------------------------------------------------------------------- git

def _git(*args: str, cwd: Path | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _sparse_paths() -> list[str]:
    last = pd.Timestamp.now().year + 1
    paths = ["src/data/circuits", "src/data/drivers"]
    paths += [f"src/data/seasons/{y}" for y in range(config.FIRST_SEASON, last + 1)]
    return paths


def update_f1db(force: bool = False) -> str:
    """Clone or fast-forward the F1DB checkout. Returns the commit hash."""
    d = config.F1DB_DIR
    if not (d / ".git").exists():
        log.info("Cloning F1DB (sparse, shallow) into %s", d)
        _git("clone", "--depth", "1", "--filter=blob:none", "--sparse", config.F1DB_REPO, str(d))
        _git("sparse-checkout", "set", *_sparse_paths(), cwd=d)
    elif force:
        log.info("Updating F1DB")
        _git("sparse-checkout", "set", *_sparse_paths(), cwd=d)
        _git("fetch", "--depth", "1", "origin", "main", cwd=d)
        _git("reset", "--hard", "FETCH_HEAD", cwd=d)
    return _git("rev-parse", "HEAD", cwd=d)


# ------------------------------------------------------------------------- parse

def _load(path: Path):
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return yaml.load(f, Loader=_Loader)


def _lap_seconds(t) -> float | None:
    """'1:24.892' -> 84.892"""
    if t is None or t == "":
        return None
    s = str(t)
    try:
        if ":" in s:
            parts = s.split(":")
            secs = 0.0
            for p in parts:
                secs = secs * 60 + float(p)
            return secs
        return float(s)
    except ValueError:
        return None


def _hhmm(v) -> str | None:
    """YAML 1.1 parses unquoted 14:00 as the sexagesimal int 840."""
    if v is None or v == "":
        return None
    if isinstance(v, int):
        return f"{v // 60:02d}:{v % 60:02d}"
    return str(v)


def _as_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _parse_all() -> dict[str, pd.DataFrame]:
    root = config.F1DB_DIR / "src" / "data"
    races, results, quali, grid, practice, sprint, entrants = [], [], [], [], [], [], []

    for season_dir in sorted((root / "seasons").iterdir()):
        if not season_dir.name.isdigit() or int(season_dir.name) < config.FIRST_SEASON:
            continue
        season = int(season_dir.name)

        for e in _load(season_dir / "entrants.yml") or []:
            for drv in e.get("drivers") or []:
                entrants.append({
                    "season": season, "constructorId": e["constructorId"],
                    "engine": e.get("engineManufacturerId"), "driverId": drv["driverId"],
                    "rounds": None if drv.get("rounds") is None else str(drv.get("rounds")), "testDriver": bool(drv.get("testDriver")),
                })

        for race_dir in sorted((season_dir / "races").iterdir()):
            r = _load(race_dir / "race.yml")
            if not r:
                continue
            race_id = int(r["id"])
            sprint_rows = _load(race_dir / "sprint-race-results.yml")
            races.append({
                "raceId": race_id, "season": season, "round": int(r["round"]),
                "date": pd.Timestamp(r["date"]), "time": _hhmm(r.get("time")),
                "grandPrixId": r["grandPrixId"], "name": r.get("officialName"),
                "circuitId": r["circuitId"], "circuitType": r.get("circuitType"),
                "direction": r.get("direction"), "courseLength": r.get("courseLength"),
                "turns": r.get("turns"), "laps": r.get("laps"),
                "qualifyingDate": str(r.get("qualifyingDate") or ""),
                "hasSprint": bool(r.get("sprintRaceDate")),
            })

            for i, row in enumerate(_load(race_dir / "race-results.yml") or []):
                results.append({
                    "raceId": race_id, "driverId": row["driverId"],
                    "constructorId": row["constructorId"], "engine": row.get("engineManufacturerId"),
                    "order": i + 1,  # classification order (DNFs ranked by laps completed)
                    "positionText": str(row["position"]),
                    "position": _as_int(row["position"]),
                    "grid": _as_int(row.get("gridPosition")),
                    "pitlaneStart": row.get("gridPosition") == "PL",
                    "laps": _as_int(row.get("laps")),
                    "points": float(row.get("points") or 0),
                    "reasonRetired": row.get("reasonRetired"),
                })

            for row in _load(race_dir / "qualifying-results.yml") or []:
                times = [_lap_seconds(row.get(k)) for k in ("q1", "q2", "q3", "time")]
                times = [t for t in times if t]
                quali.append({
                    "raceId": race_id, "driverId": row["driverId"],
                    "constructorId": row["constructorId"],
                    "qPos": _as_int(row["position"]),
                    "qBest": min(times) if times else None,
                })

            for row in _load(race_dir / "starting-grid-positions.yml") or []:
                grid.append({
                    "raceId": race_id, "driverId": row["driverId"],
                    "gridPos": _as_int(row["position"]),
                    "gridPenalty": None if row.get("gridPenalty") is None else str(row.get("gridPenalty")),
                })

            for s in (1, 2, 3, 4):
                for row in _load(race_dir / f"free-practice-{s}-results.yml") or []:
                    practice.append({
                        "raceId": race_id, "session": s, "driverId": row["driverId"],
                        "fpPos": _as_int(row["position"]),
                        "fpTime": _lap_seconds(row.get("time")),
                        "fpLaps": _as_int(row.get("laps")),
                    })

            for i, row in enumerate(sprint_rows or []):
                sprint.append({
                    "raceId": race_id, "driverId": row["driverId"],
                    "sprintOrder": i + 1, "sprintPos": _as_int(row["position"]),
                })

    circuits = []
    for p in (root / "circuits").glob("*.yml"):
        c = _load(p)
        circuits.append({
            "circuitId": c["id"], "circuitName": c.get("fullName") or c.get("name"),
            "place": c.get("placeName"), "country": c.get("countryId"),
            "lat": c.get("latitude"), "lon": c.get("longitude"), "type": c.get("type"),
        })

    seen = {r["driverId"] for r in results} | {e["driverId"] for e in entrants}
    drivers = []
    for did in seen:
        d = _load(root / "drivers" / f"{did}.yml") or {}
        drivers.append({
            "driverId": did, "driverName": d.get("name") or did.replace("-", " ").title(),
            "abbreviation": d.get("abbreviation"), "nationality": d.get("nationalityCountryId"),
            "dob": d.get("dateOfBirth"),
        })

    out = {
        "races": pd.DataFrame(races), "results": pd.DataFrame(results),
        "quali": pd.DataFrame(quali), "grid": pd.DataFrame(grid),
        "practice": pd.DataFrame(practice), "sprint": pd.DataFrame(sprint),
        "entrants": pd.DataFrame(entrants), "circuits": pd.DataFrame(circuits),
        "drivers": pd.DataFrame(drivers),
    }
    out["races"] = out["races"].merge(
        out["circuits"][["circuitId", "circuitName", "place", "country", "lat", "lon"]],
        on="circuitId", how="left",
    ).sort_values(["season", "round"]).reset_index(drop=True)
    return out


@dataclass
class F1Data:
    races: pd.DataFrame
    results: pd.DataFrame
    quali: pd.DataFrame
    grid: pd.DataFrame
    practice: pd.DataFrame
    sprint: pd.DataFrame
    entrants: pd.DataFrame
    circuits: pd.DataFrame
    drivers: pd.DataFrame
    commit: str = ""

    @property
    def completed_races(self) -> pd.DataFrame:
        done = set(self.results["raceId"])
        return self.races[self.races["raceId"].isin(done)]

    def next_race(self) -> pd.Series | None:
        done = set(self.results["raceId"])
        todo = self.races[~self.races["raceId"].isin(done)]
        return None if todo.empty else todo.iloc[0]

    def driver_names(self) -> dict[str, str]:
        return dict(zip(self.drivers["driverId"], self.drivers["driverName"]))


def load_data(update: bool = False) -> F1Data:
    """Load all tables, refreshing F1DB first if `update` (or if never fetched)."""
    commit = update_f1db(force=update)
    stamp = config.CACHE_DIR / "f1db_commit.txt"
    cached = stamp.exists() and stamp.read_text().strip() == f"{commit}:{config.FIRST_SEASON}"
    if cached and all((config.CACHE_DIR / f"{t}.parquet").exists() for t in TABLES):
        tables = {t: pd.read_parquet(config.CACHE_DIR / f"{t}.parquet") for t in TABLES}
    else:
        log.info("Parsing F1DB YAML (one-off, ~1 min)")
        tables = _parse_all()
        for name, df in tables.items():
            df.to_parquet(config.CACHE_DIR / f"{name}.parquet", index=False)
        stamp.write_text(f"{commit}:{config.FIRST_SEASON}")
    return F1Data(**tables, commit=commit)
