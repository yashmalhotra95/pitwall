"""Keep a public, timestamped record of predictions made BEFORE each race,
then score them once the results are in.

    python scripts/log_prediction.py            # save the prediction for the next race
    python scripts/log_prediction.py --score    # after a race: refresh data, retrain, then score

Predictions are appended to predictions/log.csv and never edited, so the file
is an honest live track record (the git history proves when each was made).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from f1pred.service import Predictor  # noqa: E402

LOG = ROOT / "predictions" / "log.csv"
FIELDS = ["logged_at", "raceId", "race", "date", "mode", "driver", "team", "grid",
          "win_probability"]


def save_next() -> None:
    p = Predictor()
    upcoming = [r for r in p.races if not r["completed"]]
    if not upcoming:
        print("No upcoming race in the data. Run scripts/refresh_data.py and retrain first.")
        return
    race = min(upcoming, key=lambda r: r["date"])
    pred = p.predict(race["raceId"], "auto")
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    LOG.parent.mkdir(exist_ok=True)
    new_file = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for e in pred["entries"]:
            w.writerow({"logged_at": now, "raceId": race["raceId"],
                        "race": f"{race['year']} {race['name']}", "date": race["date"],
                        "mode": pred["mode"], "driver": e["name"], "team": e["team"],
                        "grid": e["grid"], "win_probability": e["win_probability"]})
    top = pred["entries"][:3]
    print(f"Saved {pred['mode']}-qualifying prediction for the {race['year']} {race['name']}:")
    for e in top:
        print(f"  {e['name']:28s} {e['win_probability']:.0%}")


def score() -> None:
    if not LOG.exists():
        print("No predictions logged yet.")
        return
    log = pd.read_csv(LOG)
    results = pd.read_csv(ROOT / "data" / "raw" / "results.csv", na_values=["\\N"])
    drivers = pd.read_csv(ROOT / "data" / "raw" / "drivers.csv", na_values=["\\N"])
    drivers["driver"] = drivers.forename + " " + drivers.surname
    winners = (results[results.positionOrder == 1].merge(drivers, on="driverId")
               .set_index("raceId").driver)

    rows = []
    # Score the last prediction logged for each race and mode.
    for (rid, mode), g in log.groupby(["raceId", "mode"]):
        g = g[g.logged_at == g.logged_at.max()].sort_values("win_probability", ascending=False)
        if rid not in winners.index:
            print(f"{g.race.iloc[0]} ({mode}): no result yet")
            continue
        winner = winners[rid]
        hit = g.reset_index(drop=True)
        match = hit.index[hit.driver == winner]
        rank = int(match[0]) + 1 if len(match) else None
        p_win = float(hit.win_probability[match[0]]) if len(match) else 0.0
        rows.append({"race": g.race.iloc[0], "mode": mode, "favourite": hit.driver[0],
                     "winner": winner, "winner_rank": rank, "p_winner": p_win,
                     "log_loss": -np.log(max(p_win, 1e-6))})
    if not rows:
        return
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, formatters={"p_winner": "{:.0%}".format,
                                                 "log_loss": "{:.2f}".format}))
    print(f"\nLive record: favourite won {(out.winner_rank == 1).mean():.0%} of "
          f"{len(out)} logged predictions; winner in top 3 {(out.winner_rank <= 3).mean():.0%}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    score() if args.score else save_next()
