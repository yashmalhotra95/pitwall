"""Load and clean the raw Ergast-format CSV tables.

All tables use "\\N" for missing values. Every function here returns plain
pandas DataFrames so the rest of the pipeline never touches raw files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

TABLES = [
    "races", "results", "qualifying", "driver_standings", "constructor_standings",
    "sprint_results", "drivers", "constructors", "circuits", "status",
]

# Status ids that mean the car was classified as a finisher (finished or lapped).
FINISHED_STATUS = {"Finished", "Lapped"}


def _read(name: str, raw_dir: Path) -> pd.DataFrame:
    return pd.read_csv(raw_dir / f"{name}.csv", na_values=["\\N"], keep_default_na=True)


def _lap_time_to_seconds(value) -> float:
    """'1:26.572' -> 86.572. Returns NaN for missing or malformed values."""
    if not isinstance(value, str) or ":" not in value:
        return np.nan
    try:
        minutes, seconds = value.split(":")
        return int(minutes) * 60 + float(seconds)
    except ValueError:
        return np.nan


@dataclass
class F1Data:
    races: pd.DataFrame
    results: pd.DataFrame
    qualifying: pd.DataFrame
    driver_standings: pd.DataFrame
    constructor_standings: pd.DataFrame
    sprint_results: pd.DataFrame
    drivers: pd.DataFrame
    constructors: pd.DataFrame
    circuits: pd.DataFrame
    status: pd.DataFrame

    @property
    def last_completed_race(self) -> pd.Series:
        done = self.races[self.races.raceId.isin(self.results.raceId)]
        return done.sort_values("date").iloc[-1]


def load(raw_dir: Path | str = RAW_DIR) -> F1Data:
    raw_dir = Path(raw_dir)
    t = {name: _read(name, raw_dir) for name in TABLES}

    races = t["races"]
    races["date"] = pd.to_datetime(races["date"])
    races = races.sort_values(["date", "raceId"]).reset_index(drop=True)
    races["race_seq"] = np.arange(len(races))  # global chronological index

    status = t["status"]
    finished_ids = set(status.loc[status.status.isin(FINISHED_STATUS) |
                                  status.status.str.match(r"^\+\d+ Laps?$"), "statusId"])

    results = t["results"]
    # grid 0 = started from the pit lane -> treat as last on the grid.
    field = results.groupby("raceId").driverId.transform("count")
    results["grid"] = results["grid"].where(results["grid"] > 0, field)
    results["finished"] = results.statusId.isin(finished_ids).astype(int)
    results["win"] = (results.positionOrder == 1).astype(int)

    quali = t["qualifying"]
    for col in ("q1", "q2", "q3"):
        quali[col + "_s"] = quali[col].map(_lap_time_to_seconds)
    quali["best_s"] = quali[["q1_s", "q2_s", "q3_s"]].min(axis=1)

    drivers = t["drivers"]
    drivers["name"] = drivers.forename + " " + drivers.surname

    return F1Data(
        races=races, results=results, qualifying=quali,
        driver_standings=t["driver_standings"],
        constructor_standings=t["constructor_standings"],
        sprint_results=t["sprint_results"], drivers=drivers,
        constructors=t["constructors"], circuits=t["circuits"], status=status,
    )
