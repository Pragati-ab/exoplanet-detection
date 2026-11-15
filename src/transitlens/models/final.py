"""Final model: hold-out split, tuning, calibration and uncertainty estimates."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from transitlens.models import evaluate


def holdout_tids(df: pd.DataFrame, seed: int = 42, n_splits: int = 5) -> set[int]:
    """Stars (about 1/n_splits of them) reserved for the final test. Stratified by label."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, test = next(splitter.split(df, df["label"], groups=df["tid"]))
    return {int(t) for t in df["tid"].iloc[test]}


def candidates() -> list[tuple[str, dict]]:
    grid = [
        ("hgb", {"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": iters})
        for lr, leaves, iters in product([0.03, 0.05, 0.1], [8, 15, 31], [200, 400])
    ]
    return [("logreg", {}), ("rf", {}), *grid]


def cv_auc(df, columns, model_name, params, seeds=(0, 1), n_splits=5) -> tuple[float, float]:
    """Mean and std of test-fold ROC-AUC over star-grouped folds and seeds."""
    scores = []
    for seed in seeds:
        for train, test in evaluate.make_splits(df, n_splits, seed):
            model = evaluate.make_model(model_name, seed, **params)
            model.fit(df[columns].iloc[train], df["label"].iloc[train])
            p = model.predict_proba(df[columns].iloc[test])[:, 1]
            scores.append(roc_auc_score(df["label"].iloc[test], p))
    return float(np.mean(scores)), float(np.std(scores))


def _logit(p):
    q = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q)).reshape(-1, 1)


@dataclass
class CalibratedModel:
    model: object
    platt: LogisticRegression
    columns: list[str]

    def predict_raw(self, x: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(x[self.columns])[:, 1]

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return self.platt.predict_proba(_logit(self.predict_raw(x)))[:, 1]


def fit_calibrated(df, columns, model_name, params, seed=0, n_splits=5) -> CalibratedModel:
    """Train on ``df``. The Platt calibrator is fitted on out-of-fold predictions of ``df``,
    so it never sees a prediction made on a star the model was trained on."""
    oof = np.full(len(df), np.nan)
    for train, test in evaluate.make_splits(df, n_splits, seed):
        model = evaluate.make_model(model_name, seed, **params)
        model.fit(df[columns].iloc[train], df["label"].iloc[train])
        oof[test] = model.predict_proba(df[columns].iloc[test])[:, 1]
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(oof), df["label"])
    final = evaluate.make_model(model_name, seed, **params).fit(df[columns], df["label"])
    return CalibratedModel(final, platt, list(columns))


def bootstrap_ci(y, p, groups, metric, n_boot=1000, seed=0) -> tuple[float, float]:
    """95 % interval of a metric, resampling whole stars (not single signals)."""
    rng = np.random.default_rng(seed)
    by_star = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(list)
    values = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(by_star), len(by_star))
        index = np.concatenate([by_star.iloc[k] for k in pick])
        if len(np.unique(y[index])) == 2:
            values.append(metric(y[index], p[index]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def report(y, p, groups, n_boot=1000) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    auc_low, auc_high = bootstrap_ci(y, p, groups, roc_auc_score, n_boot)
    ap_low, ap_high = bootstrap_ci(y, p, groups, average_precision_score, n_boot)
    return {
        "n": len(y), "auc": roc_auc_score(y, p), "auc_lo": auc_low, "auc_hi": auc_high,
        "ap": average_precision_score(y, p), "ap_lo": ap_low, "ap_hi": ap_high,
        "brier": brier_score_loss(y, p), "ece": evaluate.expected_calibration_error(y, p),
    }


def threshold_table(y, p, thresholds=(0.3, 0.5, 0.7, 0.9)) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for t in thresholds:
        flagged = p >= t
        tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
        fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
        rows.append({
            "threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "false_positive_rate": fp / max(fp + tn, 1),
        })
    return pd.DataFrame(rows)