"""Feature engineering.

One row per (race, driver). Every feature is computed only from information
available *before* the race starts, which is enforced by shifting all rolling
windows by one race (`shift(1)`). `tests/test_features.py` checks this.

Two feature sets:
  PRE_QUALI  - known before qualifying (form, standings, track history)
  POST_QUALI - PRE_QUALI + grid position, qualifying gap, sprint result
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import F1Data

PRE_QUALI = [
    "drv_form_5", "drv_form_10", "drv_win_rate_10", "drv_podium_rate_10",
    "drv_dnf_rate_10", "drv_grid_avg_5", "con_form_5", "con_win_rate_10",
    "season_form", "season_wins", "champ_pos_prev", "champ_gap_share",
    "con_champ_pos_prev", "track_form", "track_visits", "career_starts",
    "drv_form_5_rel", "con_form_5_rel", "season_form_rel",
    "drv_form_ewm", "drv_form_ewm_rel", "last_finish", "con_pace_3", "con_pace_3_rel",
]
POST_QUALI = PRE_QUALI + ["grid", "grid_score", "pole", "log_grid", "quali_gap_pct",
                          "beat_teammate_grid", "sprint_score"]

FEATURE_LABELS = {
    "drv_form_5": "Driver form, last 5 races",
    "drv_form_10": "Driver form, last 10 races",
    "drv_win_rate_10": "Driver win rate, last 10",
    "drv_podium_rate_10": "Driver podium rate, last 10",
    "drv_dnf_rate_10": "Driver DNF rate, last 10",
    "drv_grid_avg_5": "Average grid, last 5",
    "con_form_5": "Team form, last 5 races",
    "con_win_rate_10": "Team win rate, last 10",
    "season_form": "Form this season",
    "season_wins": "Wins this season",
    "champ_pos_prev": "Championship position",
    "champ_gap_share": "Points gap to leader",
    "con_champ_pos_prev": "Team championship position",
    "track_form": "Past results at this track",
    "track_visits": "Starts at this track",
    "career_starts": "Career starts",
    "drv_form_5_rel": "Form vs best in field",
    "con_form_5_rel": "Team form vs best team",
    "season_form_rel": "Season form vs best in field",
    "grid": "Grid position",
    "grid_score": "Grid position (scaled)",
    "drv_form_ewm": "Driver form (recent races weighted)",
    "drv_form_ewm_rel": "Weighted form vs best in field",
    "last_finish": "Result in previous race",
    "con_pace_3": "Car pace (team qualifying, last 3)",
    "con_pace_3_rel": "Car pace vs fastest team",
    "beat_teammate_grid": "Out-qualified teammate",
    "pole": "Starts from pole",
    "log_grid": "Grid position (log)",
    "quali_gap_pct": "Qualifying gap to pole",
    "sprint_score": "Sprint result",
}


def _finish_score(position: pd.Series, field: pd.Series) -> pd.Series:
    """Map a finishing position to [0, 1]: winner = 1, last = 0.

    Points systems changed many times since 1950, so finishing position scaled
    by field size is a more stable signal than raw points.
    """
    return 1 - (position - 1) / (field - 1).clip(lower=1)


def _prior_rolling(df: pd.DataFrame, by, col: str, window: int | None, how="mean") -> pd.Series:
    """Rolling statistic over a group's *previous* rows only (no leakage)."""
    def f(s: pd.Series) -> pd.Series:
        prev = s.shift(1)
        roll = prev.expanding(min_periods=1) if window is None else prev.rolling(window, min_periods=1)
        return getattr(roll, how)()
    return df.groupby(by, sort=False)[col].transform(f)


def upcoming_entries(data: F1Data, race_id: int) -> pd.DataFrame:
    """Entry list for a race that has no results yet.

    Uses the qualifying table if qualifying has happened; otherwise assumes the
    line-up of the most recent completed race.
    """
    q = data.qualifying[data.qualifying.raceId == race_id]
    if len(q):
        e = q[["driverId", "constructorId"]].copy()
        e["grid"] = q["position"].values
    else:
        last = data.last_completed_race.raceId
        e = data.results.loc[data.results.raceId == last, ["driverId", "constructorId"]].copy()
        e["grid"] = np.nan
    e["raceId"] = race_id
    return e


def build(data: F1Data, extra_race_ids: list[int] | None = None) -> pd.DataFrame:
    """Return the feature table for all completed races (+ any upcoming races)."""
    cols = ["raceId", "driverId", "constructorId", "grid", "positionOrder", "finished", "win"]
    entries = data.results[cols].copy()
    for rid in extra_race_ids or []:
        if rid not in set(entries.raceId):
            entries = pd.concat([entries, upcoming_entries(data, rid)], ignore_index=True)

    races = data.races[["raceId", "year", "round", "circuitId", "race_seq", "name", "date"]]
    df = entries.merge(races, on="raceId", how="left")
    df = df.sort_values(["race_seq", "driverId"]).reset_index(drop=True)

    df["field"] = df.groupby("raceId").driverId.transform("count")
    df["finish_score"] = _finish_score(df.positionOrder, df.field)
    df["podium"] = (df.positionOrder <= 3).astype(float).where(df.positionOrder.notna())
    df["dnf"] = (1 - df.finished).where(df.positionOrder.notna())
    df["win_f"] = df.win.astype(float).where(df.positionOrder.notna())
    df["grid_score"] = _finish_score(df.grid, df.field)

    # --- driver rolling form (previous races only) ---
    df["drv_form_5"] = _prior_rolling(df, "driverId", "finish_score", 5)
    df["drv_form_10"] = _prior_rolling(df, "driverId", "finish_score", 10)
    df["drv_win_rate_10"] = _prior_rolling(df, "driverId", "win_f", 10)
    df["drv_podium_rate_10"] = _prior_rolling(df, "driverId", "podium", 10)
    df["drv_dnf_rate_10"] = _prior_rolling(df, "driverId", "dnf", 10)
    df["drv_grid_avg_5"] = _prior_rolling(df, "driverId", "grid_score", 5)
    df["career_starts"] = df.groupby("driverId").cumcount()

    # --- season so far ---
    df["season_form"] = _prior_rolling(df, ["driverId", "year"], "finish_score", None)
    df["season_wins"] = _prior_rolling(df, ["driverId", "year"], "win_f", None, how="sum").fillna(0)

    # --- track history ---
    df["track_form"] = _prior_rolling(df, ["driverId", "circuitId"], "finish_score", None)
    df["track_visits"] = df.groupby(["driverId", "circuitId"]).cumcount()

    # --- constructor form: best car per team per race ---
    team = (df.groupby(["raceId", "constructorId"], sort=False)
              .agg(race_seq=("race_seq", "first"), best=("finish_score", "max"),
                   team_win=("win_f", "max"))
              .reset_index().sort_values("race_seq"))
    team["con_form_5"] = _prior_rolling(team, "constructorId", "best", 5)
    team["con_win_rate_10"] = _prior_rolling(team, "constructorId", "team_win", 10)
    df = df.merge(team[["raceId", "constructorId", "con_form_5", "con_win_rate_10"]],
                  on=["raceId", "constructorId"], how="left")

    # --- championship standings after the previous round of the same season ---
    r = data.races[["raceId", "year", "round"]]
    # Left side: race at round R. Right side: the race whose round + 1 == R,
    # i.e. the previous round. Standings "after the previous round" are what
    # anyone could see before race R started.
    prev = r.merge(r.assign(round=r["round"] + 1), on=["year", "round"], suffixes=("", "_prev"))
    prev = prev[["raceId", "raceId_prev"]]
    df = df.merge(prev, on="raceId", how="left")

    ds = data.driver_standings[["raceId", "driverId", "points", "position"]]
    leader = ds.groupby("raceId").points.max().rename("leader_pts")
    ds = ds.join(leader, on="raceId")
    ds["champ_gap_share"] = (ds.leader_pts - ds.points) / ds.leader_pts.clip(lower=1)
    ds = ds.rename(columns={"raceId": "raceId_prev", "position": "champ_pos_prev"})
    df = df.merge(ds[["raceId_prev", "driverId", "champ_pos_prev", "champ_gap_share"]],
                  on=["raceId_prev", "driverId"], how="left")

    cs = data.constructor_standings[["raceId", "constructorId", "position"]].rename(
        columns={"raceId": "raceId_prev", "position": "con_champ_pos_prev"})
    df = df.merge(cs, on=["raceId_prev", "constructorId"], how="left")

    # --- qualifying gap to pole (percent) ---
    q = data.qualifying[["raceId", "driverId", "best_s"]].copy()
    q["pole_s"] = q.groupby("raceId").best_s.transform("min")
    q["quali_gap_pct"] = 100 * (q.best_s - q.pole_s) / q.pole_s
    df = df.merge(q[["raceId", "driverId", "quali_gap_pct"]], on=["raceId", "driverId"], how="left")

    # --- sprint result (sprint runs before the Grand Prix) ---
    s = data.sprint_results[["raceId", "driverId", "positionOrder"]].copy()
    s["sfield"] = s.groupby("raceId").driverId.transform("count")
    s["sprint_score"] = _finish_score(s.positionOrder, s.sfield)
    df = df.merge(s[["raceId", "driverId", "sprint_score"]], on=["raceId", "driverId"], how="left")

    # --- recency-weighted form and last result ---
    df["drv_form_ewm"] = df.groupby("driverId", sort=False).finish_score.transform(
        lambda s: s.shift(1).ewm(alpha=0.35, ignore_na=True).mean())
    df["last_finish"] = df.groupby("driverId", sort=False).finish_score.shift(1)

    # --- car pace: the team's best starting position over its last 3 races ---
    team_grid = (df.groupby(["raceId", "constructorId"], sort=False)
                   .agg(race_seq=("race_seq", "first"), best_grid=("grid_score", "max"))
                   .reset_index().sort_values("race_seq"))
    team_grid["con_pace_3"] = _prior_rolling(team_grid, "constructorId", "best_grid", 3)
    df = df.merge(team_grid[["raceId", "constructorId", "con_pace_3"]],
                  on=["raceId", "constructorId"], how="left")

    # --- teammate comparison on the grid (post-qualifying) ---
    team_best = df.groupby(["raceId", "constructorId"]).grid.transform("min")
    team_n = df.groupby(["raceId", "constructorId"]).grid.transform("count")
    df["beat_teammate_grid"] = ((df.grid == team_best) & (team_n > 1)).astype(float) \
        .where(df.grid.notna())

    # --- relative to the rest of this race's field (winning is relative) ---
    for col in ("drv_form_5", "con_form_5", "season_form", "drv_form_ewm", "con_pace_3"):
        df[col + "_rel"] = df[col] - df.groupby("raceId")[col].transform("max")
    df["pole"] = (df.grid == 1).astype(float).where(df.grid.notna())
    df["log_grid"] = np.log(df.grid)

    df = df.drop_duplicates(["raceId", "driverId"]).sort_values(["race_seq", "driverId"])
    return df.reset_index(drop=True)
