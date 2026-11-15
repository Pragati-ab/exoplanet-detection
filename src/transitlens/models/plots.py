"""Figures for the paper. Each function saves one PNG and returns nothing."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def roc_pr(oof: pd.DataFrame, path: Path) -> None:
    """ROC and precision-recall curves of every (feature set, model) in ``oof``."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for (feature_set, model), part in oof.groupby(["feature_set", "model"]):
        label = f"{feature_set} / {model}"
        fpr, tpr, _ = roc_curve(part["label"], part["p"])
        precision, recall, _ = precision_recall_curve(part["label"], part["p"])
        ax_roc.plot(fpr, tpr, label=label)
        ax_pr.plot(recall, precision, label=label)
    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (out-of-fold)")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (out-of-fold)")
    ax_roc.legend(fontsize=7)
    _save(fig, path)


def calibration(study: pd.DataFrame, path: Path) -> None:
    """Reliability curves of the raw and recalibrated probabilities."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    for method in ("raw", "platt", "isotonic"):
        observed, predicted = calibration_curve(
            study["label"], study[method], n_bins=10, strategy="quantile"
        )
        ax.plot(predicted, observed, marker="o", label=method)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction positive",
           title="Calibration (out-of-fold)")
    ax.legend()
    _save(fig, path)


def importance(table: pd.DataFrame, path: Path, top: int = 15) -> None:
    """Permutation importance: drop in ROC-AUC when a feature is shuffled."""
    part = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(part) + 1.5))
    ax.barh(part["feature"], part["auc_drop_mean"], xerr=part["auc_drop_std"])
    ax.set(xlabel="Drop in ROC-AUC when shuffled", title="Permutation importance")
    _save(fig, path)


def auc_by_tmag(table: pd.DataFrame, path: Path) -> None:
    """ROC-AUC in bins of Tmag (bins with too few examples are blank)."""
    labels = [f"{low:g}-{high:g}" for low, high in zip(table["tmag_low"], table["tmag_high"], strict=True)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, np.nan_to_num(table["auc"].to_numpy()))
    ax.axhline(0.5, color="k", linestyle=":")
    ax.set(xlabel="TESS magnitude", ylabel="ROC-AUC", ylim=(0.4, 1.0), title="Performance by brightness")
    _save(fig, path)