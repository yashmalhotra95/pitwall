"""Build features, run the backtest, train the final models and save artifacts.

    python -m f1pred.train                # full run (a few minutes)
    python -m f1pred.train --quick        # backtest only the last 3 seasons
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import data as data_mod
from . import evaluate, features
from .model import WinModel

ART = Path(__file__).resolve().parent.parent / "artifacts"


def upcoming_race_ids(d: data_mod.F1Data) -> list[int]:
    """Races in the latest season that have no results yet."""
    season = int(d.races.year.max())
    r = d.races[(d.races.year == season) & ~d.races.raceId.isin(d.results.raceId)]
    return r.raceId.tolist()


def permutation_importance(model: WinModel, test: pd.DataFrame, repeats: int = 5,
                           seed: int = 0) -> list[dict]:
    """How much worse race-level log loss gets when one feature is shuffled."""
    rng = np.random.default_rng(seed)

    def loss(frame):
        frame = frame.assign(p=model.predict(frame))
        return evaluate.race_metrics(frame, "p").log_loss.mean()

    base = loss(test)
    out = []
    for f in model.features:
        deltas = []
        for _ in range(repeats):
            shuffled = test.copy()
            shuffled[f] = rng.permutation(shuffled[f].to_numpy())
            deltas.append(loss(shuffled) - base)
        out.append({"feature": f, "label": features.FEATURE_LABELS[f],
                    "importance": round(float(np.mean(deltas)), 4)})
    return sorted(out, key=lambda r: -r["importance"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    ART.mkdir(exist_ok=True)

    print("Loading data ...")
    d = data_mod.load()
    upcoming = upcoming_race_ids(d)
    df = features.build(d, extra_race_ids=upcoming)
    last_season = int(d.last_completed_race.year)

    if args.quick:
        val_seasons, test_seasons = [last_season - 2], [last_season - 1, last_season]
    else:
        val_seasons = list(range(2014, 2020))
        test_seasons = list(range(2020, last_season + 1))
    print(f"Walk-forward backtest: validation {val_seasons[0]}-{val_seasons[-1]}, "
          f"test {test_seasons[0]}-{test_seasons[-1]} ...")
    bt = evaluate.backtest(df, val_seasons, test_seasons)

    print("Training final models on all completed races ...")
    models = {}
    for mode in ("pre", "post"):
        m = WinModel.for_mode(mode)
        m.weight_gb = bt["ensemble_weight_gb"][mode]
        models[mode] = m.fit(df)

    print("Permutation importance (model trained before the last 2 seasons) ...")
    holdout = df[(df.year >= last_season - 1) & df.positionOrder.notna()]
    imp_model = WinModel.for_mode("post")
    imp_model.weight_gb = bt["ensemble_weight_gb"]["post"]
    importance = permutation_importance(imp_model.fit(df[df.year < last_season - 1]), holdout)

    joblib.dump(models, ART / "models.joblib", compress=3)
    joblib.dump(df, ART / "features.joblib", compress=3)
    bt["predictions"][["raceId", "driverId", "win", "p_post_ensemble", "p_pre_ensemble"]] \
        .to_csv(ART / "backtest_predictions.csv", index=False)
    report = {k: v for k, v in bt.items() if k != "predictions"}
    report["importance"] = importance
    report["trained_through"] = models["post"].trained_through
    report["data_through"] = f"{int(d.last_completed_race.year)} {d.last_completed_race['name']}"
    report["n_training_rows"] = int(((df.year >= 2000) & df.positionOrder.notna()).sum())
    (ART / "report.json").write_text(json.dumps(report, indent=2))

    print("\nOverall backtest:")
    for name, m in report["overall"].items():
        print(f"  {name:45s} top1={m['top1_acc']:.3f} top3={m['top3_acc']:.3f} "
              f"logloss={m['log_loss']:.3f} brier={m['brier']:.3f} (n={m['races']})")
    print(f"\nDone in {time.time() - t0:.0f}s. Artifacts in {ART}")


if __name__ == "__main__":
    main()
