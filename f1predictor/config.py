"""Paths and global settings."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("F1P_DATA_DIR", ROOT / "data"))
F1DB_DIR = DATA_DIR / "f1db"            # sparse git checkout of github.com/f1db/f1db
CACHE_DIR = DATA_DIR / "cache"          # parsed tables (parquet)
WEATHER_CSV = ROOT / "data" / "weather_history.csv"  # committed, refreshed on demand
MODEL_DIR = DATA_DIR / "models"

F1DB_REPO = "https://github.com/f1db/f1db.git"

# First season loaded. 2014 = start of the turbo-hybrid era; earlier data adds
# little signal for today's grid and slows parsing.
FIRST_SEASON = int(os.environ.get("F1P_FIRST_SEASON", 2014))

# Seasons where the technical regulations were overhauled. Form carried over
# from the previous season is less reliable at the start of these years.
REG_RESET_SEASONS = {2014, 2017, 2022, 2026}

for _d in (DATA_DIR, CACHE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)
