"""Walk-forward backtest.

For every season S the models are trained only on seasons before S, then asked
to predict every race in S. This mirrors how the model is actually used and
avoids the most common mistake in sports models: a random train/test split that
lets the future leak into training.

Seasons are split in two:
  * validation seasons - used to choose the ensemble weight
  * test seasons       - never used for any choice; these are the reported numbers
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import WinModel, blend, normalise_by_race

WEIGHTS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]


def race_metrics(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    """One row per race: did the favourite win, winner's rank, log loss, Brier."""
    rows = []
    for rid, g in df.groupby("raceId", sort=False):
        if g.win.sum() != 1:
            continue
        g = g.sort_values(prob_col, ascending=False)
        rank = int(np.flatnonzero(g.win.to_numpy() == 1)[0]) + 1
        p_win = float(g.loc[g.win == 1, prob_col].iloc[0])
        rows.append({
            "raceId": rid, "year": int(g.year.iloc[0]),
            "top1": rank == 1, "top3": rank <= 3, "winner_rank": rank,
            "log_loss": -np.log(max(p_win, 1e-6)),
            "brier": float(((g[prob_col] - g.win) ** 2).sum()),
        })
    return pd.DataFrame(rows)


def _baseline_probs(df: pd.DataFrame, score: pd.Series, lower_is_better: bool) -> np.ndarray:
    """Give the baseline's pick 100%: pole sitter, form leader, or points leader."""
    key = (-score if lower_is_better else score).fillna(-np.inf)
    best = key.groupby(df.raceId).transform("max")
    pick = (key == best).astype(float)
    return (pick / pick.groupby(df.raceId).transform("sum")).to_numpy()


def summarise(m: pd.DataFrame) -> dict:
    return {
        "races": int(len(m)),
        "top1_acc": round(float(m.top1.mean()), 4),
        "top3_acc": round(float(m.top3.mean()), 4),
        "log_loss": round(float(m.log_loss.mean()), 4),
        "brier": round(float(m.brier.mean()), 4),
    }


def _walk_forward(df: pd.DataFrame, seasons: list[int], log) -> pd.DataFrame:
    preds = []
    for season in seasons:
        train = df[df.year < season]
        test = df[(df.year == season) & df.positionOrder.notna()].copy()
        if test.empty:
            continue
        for mode in ("pre", "post"):
            m = WinModel.for_mode(mode).fit(train)
            test[f"raw_{mode}_gb"] = m.raw_scores(test, "gb")
            test[f"raw_{mode}_lr"] = m.raw_scores(test, "lr")
        log(f"  {season}: {test.raceId.nunique()} races")
        preds.append(test)
    return pd.concat(preds, ignore_index=True)


def backtest(df: pd.DataFrame, val_seasons: list[int], test_seasons: list[int],
             log=print) -> dict:
    allp = _walk_forward(df, val_seasons + test_seasons, log)
    rid = allp.raceId.to_numpy()

    # 1) choose the ensemble weight on validation seasons only
    val = allp.year.isin(val_seasons)
    chosen, sweep = {}, {}
    for mode in ("pre", "post"):
        sweep[mode] = {}
        for w in WEIGHTS:
            p = normalise_by_race(rid, blend(allp[f"raw_{mode}_gb"], allp[f"raw_{mode}_lr"], w))
            allp["_p"] = p
            sweep[mode][w] = round(float(race_metrics(allp[val], "_p").log_loss.mean()), 4)
        chosen[mode] = min(sweep[mode], key=sweep[mode].get)
        log(f"  {mode}-qualifying ensemble weight on GB: {chosen[mode]} "
            f"(validation log loss {sweep[mode][chosen[mode]]})")
        allp[f"p_{mode}_ensemble"] = normalise_by_race(
            rid, blend(allp[f"raw_{mode}_gb"], allp[f"raw_{mode}_lr"], chosen[mode]))
        allp[f"p_{mode}_gb"] = normalise_by_race(rid, allp[f"raw_{mode}_gb"].to_numpy())
        allp[f"p_{mode}_lr"] = normalise_by_race(rid, allp[f"raw_{mode}_lr"].to_numpy())
    allp = allp.drop(columns="_p")

    allp["p_base_pole"] = _baseline_probs(allp, allp.grid, lower_is_better=True)
    allp["p_base_leader"] = _baseline_probs(allp, allp.champ_pos_prev, lower_is_better=True)
    allp["p_base_form"] = _baseline_probs(allp, allp.drv_form_5, lower_is_better=False)

    # A fair probabilistic baseline: how often each grid slot won historically
    # (2000 until the first test season), normalised per race.
    hist = df[(df.year >= 2000) & (df.year < test_seasons[0]) & df.positionOrder.notna()]
    slot_rate = (hist.groupby(hist.grid.clip(upper=20)).win.mean() + 1e-3)
    allp["p_base_gridrate"] = normalise_by_race(
        rid, allp.grid.clip(upper=20).map(slot_rate).fillna(1e-3).to_numpy())

    candidates = {
        "PitWall ensemble (after qualifying)": "p_post_ensemble",
        "Gradient boosting only (after qualifying)": "p_post_gb",
        "Logistic regression only (after qualifying)": "p_post_lr",
        "PitWall ensemble (before qualifying)": "p_pre_ensemble",
        "Baseline: pole sitter wins": "p_base_pole",
        "Baseline: historical win rate by grid slot": "p_base_gridrate",
        "Baseline: championship leader wins": "p_base_leader",
        "Baseline: best recent form wins": "p_base_form",
    }
    test = allp[allp.year.isin(test_seasons)]
    overall, by_season = {}, {}
    for name, col in candidates.items():
        m = race_metrics(test, col)
        overall[name] = summarise(m)
        by_season[name] = {int(y): summarise(g) for y, g in m.groupby("year")}

    # Reliability on test seasons: predicted win chance vs how often it happened.
    bins = [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, 1.0001]
    rel = (test.assign(bin=pd.cut(test.p_post_ensemble, bins, right=False))
           .groupby("bin", observed=True)
           .agg(predicted=("p_post_ensemble", "mean"), actual=("win", "mean"), n=("win", "size"))
           .reset_index(drop=True))
    calibration = rel[rel.n >= 10].round(4).to_dict(orient="records")

    return {"validation_seasons": val_seasons, "test_seasons": test_seasons,
            "ensemble_weight_gb": chosen, "weight_sweep": sweep,
            "overall": overall, "by_season": by_season,
            "calibration": calibration, "predictions": allp}
