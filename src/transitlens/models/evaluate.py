"""Baseline models, grouped cross-validation, calibration and error analysis.

Every split is by star (``tid``): all signals of one star are in the same fold, so a model is
never tested on a star it has seen. Splits are made once per seed and reused for every model
and feature set, so comparisons between them are paired.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from transitlens.features.centroid import CENTROID_FEATURES
from transitlens.features.transit import (
    EPHEMERIS_FEATURES,
    LIGHTCURVE_FEATURES,
    STELLAR_FEATURES,
    SYSTEMATIC_FEATURES,
)

_SYSTEMATICS_NO_NSECTORS = [f for f in SYSTEMATIC_FEATURES if f != "n_sectors"]
_ALL_22 = EPHEMERIS_FEATURES + STELLAR_FEATURES + LIGHTCURVE_FEATURES + _SYSTEMATICS_NO_NSECTORS
FEATURE_SETS = {
    "tmag_only": ["tmag"],
    "catalogue": EPHEMERIS_FEATURES + STELLAR_FEATURES,
    "lightcurve": LIGHTCURVE_FEATURES,
    "lightcurve+systematics": LIGHTCURVE_FEATURES + _SYSTEMATICS_NO_NSECTORS,
    "all": _ALL_22,
    "all+centroid": _ALL_22 + CENTROID_FEATURES,
    "all_with_nsectors": (
        EPHEMERIS_FEATURES + STELLAR_FEATURES + LIGHTCURVE_FEATURES + SYSTEMATIC_FEATURES
    ),
}
MODELS = ["logreg", "rf", "hgb"]
TMAG_EDGES = [0.0, 10.0, 11.0, 12.0, 13.0, 30.0]


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(name: str, seed: int = 0, **params):
    """A fresh, untrained model. Missing values are handled inside every model.

    ``params`` overrides the default settings of the gradient-boosting model only.
    """
    if name == "logreg":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("log", FunctionTransformer(_signed_log)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, C=1.0)),
        ])
    if name == "rf":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed
            ),
        )
    if name == "hgb":
        settings = {
            "max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15,
            "l2_regularization": 1.0, "random_state": seed, **params,
        }
        return HistGradientBoostingClassifier(**settings)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def prepare(features: pd.DataFrame) -> pd.DataFrame:
    """Keep the measurable signals. Returns a copy with a clean integer label."""
    df = features[features["usable"].astype(bool)].copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def make_splits(df: pd.DataFrame, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified, grouped (by star) train/test index pairs."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(df, df["label"], groups=df["tid"]))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean |observed rate - mean prediction| over equal-width probability bins, weighted."""
    index = np.minimum((p * bins).astype(int), bins - 1)
    error = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            error += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(error)


def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "auc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
    }


def cross_validate(
    df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    models: list[str],
    n_splits: int = 5,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-fold metrics, out-of-fold predictions of the first seed)."""
    rows, oof_parts = [], []
    for seed in seeds:
        splits = make_splits(df, n_splits, seed)
        for set_name, columns in feature_sets.items():
            x = df[columns]
            for model_name in models:
                oof = np.full(len(df), np.nan)
                for fold, (train, test) in enumerate(splits):
                    model = make_model(model_name, seed).fit(x.iloc[train], df["label"].iloc[train])
                    p = model.predict_proba(x.iloc[test])[:, 1]
                    oof[test] = p
                    rows.append({
                        "feature_set": set_name, "model": model_name, "seed": seed,
                        "fold": fold, "n_test": len(test),
                        **_scores(df["label"].iloc[test].to_numpy(), p),
                    })
                if seed == seeds[0]:
                    oof_parts.append(pd.DataFrame({
                        "feature_set": set_name, "model": model_name, "tid": df["tid"],
                        "toi": df["toi"], "label": df["label"], "tmag": df["tmag"], "p": oof,
                    }))
    return pd.DataFrame(rows), pd.concat(oof_parts, ignore_index=True)


def summarize(metrics: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread over folds and seeds, plus pooled out-of-fold scores of the first seed."""
    grouped = metrics.groupby(["feature_set", "model"])
    table = grouped[["auc", "ap", "brier"]].agg(["mean", "std"])
    table.columns = ["_".join(column) for column in table.columns]
    pooled = oof.groupby(["feature_set", "model"]).apply(
        lambda g: pd.Series({
            "pooled_auc": roc_auc_score(g["label"], g["p"]),
            "pooled_ap": average_precision_score(g["label"], g["p"]),
        }),
        include_groups=False,
    )
    return table.join(pooled).reset_index().sort_values("auc_mean", ascending=False)


def metrics_by_bin(
    oof: pd.DataFrame, edges: list[float] = TMAG_EDGES, min_per_class: int = 15
) -> pd.DataFrame:
    """AUC in bins of Tmag, to check the model is not just separating bright from faint stars."""
    rows = []
    for low, high in pairwise(edges):
        part = oof[(oof["tmag"] >= low) & (oof["tmag"] < high)]
        counts = part["label"].value_counts()
        row = {"tmag_low": low, "tmag_high": high, "n": len(part),
               "n_positive": int(counts.get(1, 0)), "n_negative": int(counts.get(0, 0))}
        enough = counts.get(1, 0) >= min_per_class and counts.get(0, 0) >= min_per_class
        row["auc"] = roc_auc_score(part["label"], part["p"]) if enough else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_study(
    df: pd.DataFrame, columns: list[str], model_name: str, n_splits: int = 5, seed: int = 0
) -> pd.DataFrame:
    """Out-of-fold probabilities, raw and after Platt or isotonic calibration.

    In each outer fold the training stars are split again (by star): the model is fitted on
    75 % and the calibrator on the other 25 %, so calibration never uses the test fold.
    """
    x, y = df[columns], df["label"].to_numpy()
    raw, platt, isotonic = (np.full(len(df), np.nan) for _ in range(3))
    for train, test in make_splits(df, n_splits, seed):
        inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        fit_idx, cal_idx = next(inner.split(train, groups=df["tid"].iloc[train]))
        fit_idx, cal_idx = train[fit_idx], train[cal_idx]
        model = make_model(model_name, seed).fit(x.iloc[fit_idx], y[fit_idx])
        p_cal = model.predict_proba(x.iloc[cal_idx])[:, 1]
        p_test = model.predict_proba(x.iloc[test])[:, 1]
        raw[test] = p_test

        def logit(p):
            q = np.clip(p, 1e-4, 1 - 1e-4)
            return np.log(q / (1 - q)).reshape(-1, 1)

        sigmoid = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_cal), y[cal_idx])
        platt[test] = sigmoid.predict_proba(logit(p_test))[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p_cal, y[cal_idx])
        isotonic[test] = iso.predict(p_test)
    return pd.DataFrame({
        "tid": df["tid"], "label": y, "raw": raw, "platt": platt, "isotonic": isotonic,
    })


def calibration_summary(study: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in ("raw", "platt", "isotonic"):
        p = study[method].to_numpy()
        y = study["label"].to_numpy()
        rows.append({"method": method, "brier": brier_score_loss(y, p),
                     "ece": expected_calibration_error(y, p), "auc": roc_auc_score(y, p)})
    return pd.DataFrame(rows)


def importance_cv(
    df: pd.DataFrame, columns: list[str], model_name: str,
    n_splits: int = 5, seed: int = 0, n_repeats: int = 5,
) -> pd.DataFrame:
    """Drop in test-fold ROC-AUC when one feature is shuffled; mean and spread over folds."""
    x, y = df[columns], df["label"]
    per_fold = []
    for train, test in make_splits(df, n_splits, seed):
        model = make_model(model_name, seed).fit(x.iloc[train], y.iloc[train])
        result = permutation_importance(
            model, x.iloc[test], y.iloc[test], scoring="roc_auc",
            n_repeats=n_repeats, random_state=seed,
        )
        per_fold.append(result.importances_mean)
    stacked = np.vstack(per_fold)
    table = pd.DataFrame({
        "feature": columns, "auc_drop_mean": stacked.mean(axis=0), "auc_drop_std": stacked.std(axis=0),
    })
    return table.sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)


def worst_errors(oof: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """The most confident wrong predictions, for the error analysis."""
    wrong = oof.assign(error=np.abs(oof["label"] - oof["p"]))
    return wrong.sort_values("error", ascending=False).head(n).reset_index(drop=True)