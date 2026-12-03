"""Prediction service used by the API: loads artifacts once, answers queries."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import RAW_DIR
from .features import FEATURE_LABELS

ART = Path(__file__).resolve().parent.parent / "artifacts"


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


class Predictor:
    def __init__(self, art_dir: Path = ART, raw_dir: Path = RAW_DIR):
        self.models = joblib.load(art_dir / "models.joblib")
        self.df = joblib.load(art_dir / "features.joblib")
        self.report = json.loads((art_dir / "report.json").read_text())
        bt = pd.read_csv(art_dir / "backtest_predictions.csv")
        self.backtest = bt.set_index(["raceId", "driverId"])
        drivers = pd.read_csv(raw_dir / "drivers.csv", na_values=["\\N"])
        drivers["name"] = drivers.forename + " " + drivers.surname
        self.drivers = drivers.set_index("driverId")
        self.teams = pd.read_csv(raw_dir / "constructors.csv").set_index("constructorId")
        self.circuits = pd.read_csv(raw_dir / "circuits.csv").set_index("circuitId")

    # ------------------------------------------------------------------ races
    @cached_property
    def races(self) -> list[dict]:
        """Races the app can show: backtest (out-of-sample) seasons + upcoming."""
        test_seasons = set(self.report["test_seasons"])
        g = self.df.groupby("raceId").agg(
            year=("year", "first"), round=("round", "first"), name=("name", "first"),
            date=("date", "first"), circuitId=("circuitId", "first"),
            completed=("positionOrder", lambda s: bool(s.notna().any())))
        g = g[g.year.isin(test_seasons) | ~g.completed].sort_values("date", ascending=False)
        out = []
        for rid, r in g.iterrows():
            c = self.circuits.loc[r.circuitId]
            out.append({"raceId": int(rid), "year": int(r.year), "round": int(r["round"]),
                        "name": r["name"], "date": str(pd.Timestamp(r.date).date()),
                        "circuit": c["name"], "country": c["country"],
                        "completed": bool(r.completed)})
        return out

    def race_meta(self, race_id: int) -> dict | None:
        return next((r for r in self.races if r["raceId"] == race_id), None)

    # ------------------------------------------------------------- predictions
    def _rows(self, race_id: int) -> pd.DataFrame:
        return self.df[self.df.raceId == race_id].copy()

    def predict(self, race_id: int, mode: str = "auto") -> dict:
        meta = self.race_meta(race_id)
        if meta is None:
            raise KeyError(race_id)
        race = self._rows(race_id)
        if mode == "auto":
            mode = "post" if race.grid.notna().all() else "pre"
        if mode == "post" and race.grid.isna().any():
            raise ValueError("Qualifying hasn't happened yet: use mode=pre or a what-if grid.")

        if meta["completed"]:
            # Completed race: show the walk-forward prediction made by a model
            # that had NOT seen this race (out-of-sample), not the final model.
            col = f"p_{mode}_ensemble"
            probs = [self.backtest.loc[(race_id, d), col] for d in race.driverId]
            factors = [[] for _ in probs]
            source = "Out-of-sample: model trained only on earlier seasons"
        else:
            model = self.models[mode]
            probs = model.predict(race)
            factors = model.explain_race(race)
            source = f"Live model trained through {model.trained_through}"
        return self._package(meta, race, np.asarray(probs, float), factors, mode, source)

    def what_if(self, race_id: int, grid_order: list[int]) -> dict:
        """Post-qualifying prediction for a grid order the user chooses."""
        meta = self.race_meta(race_id)
        if meta is None:
            raise KeyError(race_id)
        race = self._rows(race_id)
        ids = set(race.driverId)
        if set(grid_order) != ids or len(grid_order) != len(ids):
            raise ValueError("grid_order must list every driver in this race exactly once")
        pos = {d: i + 1 for i, d in enumerate(grid_order)}
        race["grid"] = race.driverId.map(pos).astype(float)
        n = len(race)
        race["grid_score"] = 1 - (race.grid - 1) / (n - 1)
        race["pole"] = (race.grid == 1).astype(float)
        race["log_grid"] = np.log(race.grid)
        best = race.groupby("constructorId").grid.transform("min")
        cnt = race.groupby("constructorId").grid.transform("count")
        race["beat_teammate_grid"] = ((race.grid == best) & (cnt > 1)).astype(float)
        race["quali_gap_pct"] = np.nan     # lap times unknown in a what-if
        model = self.models["post"]
        return self._package(meta, race, model.predict(race), model.explain_race(race),
                             "post", "What-if grid, live model")

    def _package(self, meta, race, probs, factors, mode, source) -> dict:
        race = race.assign(prob=probs, factors=factors).sort_values("prob", ascending=False)
        entries = []
        for _, r in race.iterrows():
            d, t = self.drivers.loc[r.driverId], self.teams.loc[r.constructorId]
            entries.append({
                "driverId": int(r.driverId), "code": _clean(d.code) or d.surname[:3].upper(),
                "name": d["name"], "team": t["name"], "constructorId": int(r.constructorId),
                "grid": _clean(r.grid), "win_probability": round(float(r.prob), 4),
                "finish": _clean(r.positionOrder), "factors": r.factors,
            })
        winner = next((e for e in entries if e["finish"] == 1), None)
        return {"race": meta, "mode": mode, "source": source, "entries": entries,
                "actual_winner": winner["name"] if winner else None,
                "favourite_won": bool(winner and entries[0]["driverId"] == winner["driverId"]),
                "winner_rank": (next(i for i, e in enumerate(entries, 1) if e["finish"] == 1)
                                if winner else None)}

    def model_card(self) -> dict:
        r = self.report
        return {
            "data_through": r["data_through"], "trained_through": r["trained_through"],
            "training_rows": r["n_training_rows"],
            "validation_seasons": r["validation_seasons"], "test_seasons": r["test_seasons"],
            "ensemble_weight_gb": r["ensemble_weight_gb"],
            "overall": r["overall"], "by_season": r["by_season"],
            "calibration": r["calibration"], "importance": r["importance"][:12],
            "feature_labels": FEATURE_LABELS,
        }
