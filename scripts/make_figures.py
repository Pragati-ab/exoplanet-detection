"""Figures for the paper, drawn from the hold-out test (results/final/).

Needs: results/final/test_predictions.csv, test_auc_by_tmag.csv, dev_model_selection.csv,
data/processed/features.csv and split.csv (all written by scripts/final_evaluation.py).
Writes PNGs to results/final/figures/.

Usage:
    python scripts/make_figures.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from transitlens import config
from transitlens.models import evaluate, final

RESULTS = config.PROJECT_ROOT / "results" / "final"
FIGURES = RESULTS / "figures"
SETS = {
    "tmag_only": "Brightness only",
    "catalogue": "Catalogue values",
    "lightcurve+systematics": "Light-curve evidence",
    "all": "All features",
}
THRESHOLD = 0.5


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGURES / name)


def roc_and_pr(pred: pd.DataFrame) -> None:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.8))
    y = pred["label"].to_numpy()
    for key, name in SETS.items():
        p = pred[f"p_{key}"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        ax_pr.plot(recall, precision, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax_pr.axhline(y.mean(), color="k", linestyle=":", linewidth=1)
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_pr.legend(loc="lower left", fontsize=8)
    save(fig, "roc_pr.png")


def confusion(pred: pd.DataFrame) -> None:
    y = pred["label"].to_numpy()
    flagged = (pred["p_all"].to_numpy() >= THRESHOLD).astype(int)
    counts = confusion_matrix(y, flagged)
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(share, vmin=0, vmax=1, cmap="Blues")
    names = ["Not a planet", "Planet"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="True label",
           title=f"Confusion matrix (threshold {THRESHOLD})")
    for i in range(2):
        for j in range(2):
            colour = "white" if share[i, j] > 0.5 else "black"
            ax.text(j, i, f"{counts[i, j]}\n({100 * share[i, j]:.0f}% of row)",
                    ha="center", va="center", color=colour)
    save(fig, "confusion_matrix.png")


def calibration(pred: pd.DataFrame) -> None:
    y, p = pred["label"].to_numpy(), pred["p_all"].to_numpy()
    observed, predicted = calibration_curve(y, p, n_bins=8, strategy="quantile")
    fig, (ax, hist) = plt.subplots(
        2, 1, figsize=(5.5, 6.5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "k:", label="perfect calibration")
    ax.plot(predicted, observed, marker="o", label="All features (calibrated)")
    ax.set(ylabel="Observed fraction of planets", title="Calibration on the hold-out test")
    ax.legend()
    hist.hist(p, bins=20, range=(0, 1), color="grey")
    hist.set(xlabel="Predicted probability of planet", ylabel="Signals")
    save(fig, "calibration.png")


def probability_histogram(pred: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(pred.loc[pred["label"] == 1, "p_all"], bins=bins, alpha=0.6, label="True planets")
    ax.hist(pred.loc[pred["label"] == 0, "p_all"], bins=bins, alpha=0.6, label="False positives / alarms")
    ax.set(xlabel="Predicted probability of planet", ylabel="Signals",
           title="Score distribution by true class")
    ax.legend()
    save(fig, "score_distribution.png")


def auc_by_tmag() -> None:
    table = pd.read_csv(RESULTS / "test_auc_by_tmag.csv")
    labels = [f"{lo:g}-{hi:g}\n(n={n})" for lo, hi, n in
              zip(table["tmag_low"], table["tmag_high"], table["n"], strict=True)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(labels, table["auc"].fillna(0))
    ax.axhline(0.5, color="k", linestyle=":")
    ax.set(ylim=(0.4, 1.0), xlabel="TESS magnitude (larger = fainter)", ylabel="ROC-AUC",
           title="Hold-out performance by brightness")
    save(fig, "auc_by_tmag.png")


def importance() -> None:
    """Permutation importance of the dev-trained model, measured on the hold-out stars."""
    raw = pd.read_csv(config.PROCESSED_DIR / "features.csv")
    df = evaluate.prepare(raw)
    split = pd.read_csv(config.PROCESSED_DIR / "split.csv")
    test_tids = set(split.loc[split["split"] == "test", "tid"])
    is_test = df["tid"].isin(test_tids)
    dev, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)

    chosen = pd.read_csv(RESULTS / "dev_model_selection.csv").iloc[0]
    columns = evaluate.FEATURE_SETS["all"]
    model = evaluate.make_model(chosen["model"], 0, **json.loads(chosen["params"]))
    model.fit(dev[columns], dev["label"])
    result = permutation_importance(
        model, test[columns], test["label"], scoring="roc_auc", n_repeats=20, random_state=0)
    table = pd.DataFrame({"feature": columns, "auc_drop": result.importances_mean,
                          "auc_drop_std": result.importances_std})
    table = table.sort_values("auc_drop", ascending=False)
    table.to_csv(RESULTS / "test_permutation_importance.csv", index=False)

    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.barh(top["feature"], top["auc_drop"], xerr=top["auc_drop_std"])
    ax.set(xlabel="Drop in hold-out ROC-AUC when the feature is shuffled",
           title="Feature importance")
    save(fig, "feature_importance.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(RESULTS / "test_predictions.csv")
    print(f"{len(pred)} hold-out signals")
    roc_and_pr(pred)
    confusion(pred)
    calibration(pred)
    probability_histogram(pred)
    auc_by_tmag()
    importance()
    worst = pred.assign(error=(pred["label"] - pred["p_all"]).abs())
    worst = worst.sort_values("error", ascending=False).head(20)
    worst[["tid", "toi", "tfopwg_disp", "label", "tmag", "p_all", "error"]].to_csv(
        RESULTS / "test_worst_errors.csv", index=False)
    print("wrote", RESULTS / "test_worst_errors.csv")
    _ = final  # imported so a missing module fails early


if __name__ == "__main__":
    main()