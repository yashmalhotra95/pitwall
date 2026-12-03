"""Win-probability model.

Each driver gets a raw score from a weighted ensemble of
  * a gradient-boosted tree model (non-linear, handles missing values), and
  * a regularised logistic regression (stable, well calibrated),
and the scores are then normalised *within each race* so the field's win
probabilities add up to 100%. That turns a per-driver binary classifier into a
per-race ranking model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_LABELS, POST_QUALI, PRE_QUALI

TRAIN_FROM_YEAR = 2000      # earlier eras behave too differently to help
RECENCY_DECAY = 0.85        # weight of a season = DECAY ** (seasons ago)


def blend(p_gb: np.ndarray, p_lr: np.ndarray, w: float) -> np.ndarray:
    """Weighted average in log-odds space (a geometric blend of the two models)."""
    eps = 1e-6
    logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    z = w * logit(p_gb) + (1 - w) * logit(p_lr)
    return 1 / (1 + np.exp(-z))


def normalise_by_race(race_ids: np.ndarray, raw: np.ndarray) -> np.ndarray:
    s = pd.Series(raw).groupby(race_ids).transform("sum").to_numpy()
    return raw / np.where(s > 0, s, 1)


@dataclass
class WinModel:
    features: list[str]
    weight_gb: float = 0.5      # set from the validation seasons in train.py
    gb: HistGradientBoostingClassifier = field(default=None, repr=False)
    lr: object = field(default=None, repr=False)
    trained_through: str = ""
    active: list[str] = field(default_factory=list)

    @classmethod
    def for_mode(cls, mode: str) -> "WinModel":
        return cls(features=POST_QUALI if mode == "post" else PRE_QUALI)

    def fit(self, df: pd.DataFrame) -> "WinModel":
        train = df[(df.year >= TRAIN_FROM_YEAR) & df.positionOrder.notna()]
        # A feature can be entirely missing in early eras (e.g. sprints began in
        # 2021); such columns carry no information for this fit, so drop them.
        self.active = [f for f in self.features if train[f].notna().any()]
        X, y = train[self.active], train["win"].astype(int)
        w = RECENCY_DECAY ** (train.year.max() - train.year)

        # Shallow, heavily regularised trees: ~1 winner per 20 rows means the
        # positive class is small. Settings chosen by log loss on 2014-2019.
        self.gb = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=7,
            min_samples_leaf=100, l2_regularization=2.0, random_state=7)
        self.gb.fit(X, y, sample_weight=w)

        self.lr = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        self.lr.fit(X, y, logisticregression__sample_weight=w)

        last = train.sort_values("date").iloc[-1]
        self.trained_through = f"{int(last.year)} {last['name']}"
        return self

    # -- scoring -------------------------------------------------------------
    def raw_scores(self, X: pd.DataFrame, which: str = "ensemble") -> np.ndarray:
        X = X[self.active]
        p_gb = self.gb.predict_proba(X)[:, 1]
        if which == "gb":
            return p_gb
        p_lr = self.lr.predict_proba(X)[:, 1]
        if which == "lr":
            return p_lr
        return blend(p_gb, p_lr, self.weight_gb)

    def predict(self, df: pd.DataFrame, which: str = "ensemble") -> np.ndarray:
        """Win probability per row, normalised so each race sums to 1."""
        return normalise_by_race(df.raceId.to_numpy(), self.raw_scores(df, which))

    # -- explanation -----------------------------------------------------------
    def explain_race(self, race: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
        """Per-driver drivers of the prediction.

        For each driver and feature, replace that driver's value with the field
        median and measure how much their win probability changes. Positive
        impact = this feature pushes the driver's chances up.
        """
        X = race[self.features].reset_index(drop=True)
        raw = self.raw_scores(X)
        total = raw.sum()
        p = raw / total
        medians = X.median(numeric_only=True)

        rows, idx = [], []
        for f in self.features:
            if pd.isna(medians.get(f)):
                continue
            Xf = X.copy()
            Xf[f] = medians[f]
            rows.append(Xf)
            idx.append(f)
        if not rows:
            return [[] for _ in range(len(X))]
        stacked = pd.concat(rows, ignore_index=True)
        raw_alt = self.raw_scores(stacked).reshape(len(idx), len(X))
        p_alt = raw_alt / (total - raw + raw_alt)
        impact = p[None, :] - p_alt            # features x drivers

        out = []
        for j in range(len(X)):
            order = np.argsort(-np.abs(impact[:, j]))[:top_k]
            out.append([{
                "feature": idx[i], "label": FEATURE_LABELS.get(idx[i], idx[i]),
                "value": None if pd.isna(X.loc[j, idx[i]]) else float(X.loc[j, idx[i]]),
                "impact": float(impact[i, j]),
            } for i in order if abs(impact[i, j]) > 1e-4])
        return out
