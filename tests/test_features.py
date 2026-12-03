"""Leakage tests: a race's features must not change when its own result, or any
later result, is removed from the data."""
import numpy as np
import pandas as pd
import pytest

from f1pred import data as data_mod
from f1pred import features


@pytest.fixture(scope="module")
def d():
    return data_mod.load()


def _truncate(d, race_id):
    """Copy of the data as it looked just before `race_id` started."""
    cutoff = d.races.loc[d.races.raceId == race_id, "date"].iloc[0]
    later = set(d.races.loc[d.races.date >= cutoff, "raceId"])
    keep = lambda t: t[~t.raceId.isin(later)].copy()
    return data_mod.F1Data(
        races=d.races, results=keep(d.results), qualifying=d.qualifying,
        driver_standings=keep(d.driver_standings),
        constructor_standings=keep(d.constructor_standings),
        sprint_results=keep(d.sprint_results), drivers=d.drivers,
        constructors=d.constructors, circuits=d.circuits, status=d.status)


@pytest.mark.parametrize("year,rnd", [(2023, 10), (2025, 5), (2026, 2)])
def test_pre_race_features_do_not_see_the_race(d, year, rnd):
    rid = int(d.races[(d.races.year == year) & (d.races["round"] == rnd)].raceId.iloc[0])
    full = features.build(d)
    past = features.build(_truncate(d, rid), extra_race_ids=[rid])

    full_r = full[full.raceId == rid].set_index("driverId").sort_index()
    past_r = past[past.raceId == rid].set_index("driverId")

    # Only drivers present in both versions (the entry list is approximated
    # from the previous race when results are hidden).
    common = full_r.index.intersection(past_r.index)
    assert len(common) >= 15
    # Relative-to-field features depend on who is in the field, so compare the
    # driver-level features only.
    cols = [c for c in features.PRE_QUALI if not c.endswith("_rel")]
    a = full_r.loc[common, cols].astype(float)
    b = past_r.loc[common, cols].astype(float)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_standings_come_from_previous_round(d):
    df = features.build(d)
    r = d.races.set_index("raceId")
    sample = df[(df.year == 2024) & (df["round"] > 1)].dropna(subset=["raceId_prev"])
    prev_round = sample.raceId_prev.astype(int).map(r["round"])
    assert (prev_round == sample["round"] - 1).all()


def test_round_one_has_no_standings(d):
    df = features.build(d)
    first = df[(df.year == 2025) & (df["round"] == 1)]
    assert first.champ_pos_prev.isna().all()


def test_probabilities_sum_to_one_per_race(d):
    from f1pred.model import WinModel
    df = features.build(d)
    m = WinModel.for_mode("post").fit(df[df.year < 2025])
    test = df[df.year == 2025]
    p = m.predict(test)
    sums = pd.Series(p).groupby(test.raceId.to_numpy()).sum()
    assert np.allclose(sums, 1.0)
