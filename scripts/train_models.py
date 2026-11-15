"""Train and evaluate the baseline models on data/processed/features.csv.

Writes tables and figures to results/. Splits are grouped by star. Takes a few minutes.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --seeds 1      # quick check
"""
from __future__ import annotations

import argparse

import pandas as pd

from transitlens import config
from transitlens.models import evaluate, plots

RESULTS_DIR = config.PROJECT_ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3, help="repeats of the 5-fold split")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    path = config.PROCESSED_DIR / "features.csv"
    if not path.exists():
        raise SystemExit("No features.csv. Run scripts/build_features.py first.")
    raw = pd.read_csv(path)
    df = evaluate.prepare(raw)
    print(f"{len(raw)} signals in features.csv, {len(df)} usable "
          f"({(df['label'] == 1).sum()} positive, {(df['label'] == 0).sum()} negative), "
          f"{df['tid'].nunique()} stars")
    print("unusable by reason:", dict(raw.loc[~raw["usable"].astype(bool), "reason"].value_counts()))

    RESULTS_DIR.mkdir(exist_ok=True)
    metrics, oof = evaluate.cross_validate(
        df, evaluate.FEATURE_SETS, evaluate.MODELS, n_splits=args.folds,
        seeds=tuple(range(args.seeds)),
    )
    summary = evaluate.summarize(metrics, oof)
    metrics.to_csv(RESULTS_DIR / "cv_metrics_per_fold.csv", index=False)
    oof.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)
    summary.to_csv(RESULTS_DIR / "cv_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== cross-validated results (mean/std over folds and seeds) ===")
    print(summary.round(3).to_string(index=False))

    best = summary[summary["feature_set"] == "all"].iloc[0]
    best_model = best["model"]
    columns = evaluate.FEATURE_SETS["all"]
    print(f"\nBest model on all features: {best_model} (AUC {best['auc_mean']:.3f})")

    best_oof = oof[(oof["feature_set"] == "all") & (oof["model"] == best_model)]
    by_tmag = evaluate.metrics_by_bin(best_oof)
    by_tmag.to_csv(RESULTS_DIR / "auc_by_tmag.csv", index=False)
    print("\n=== AUC by Tmag bin ===")
    print(by_tmag.round(3).to_string(index=False))

    study = evaluate.calibration_study(df, columns, best_model, n_splits=args.folds)
    calibration = evaluate.calibration_summary(study)
    calibration.to_csv(RESULTS_DIR / "calibration_summary.csv", index=False)
    print("\n=== calibration (lower Brier / ECE is better) ===")
    print(calibration.round(4).to_string(index=False))

    importance = evaluate.importance_cv(df, columns, best_model, n_splits=args.folds)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    print("\n=== permutation importance (top 10) ===")
    print(importance.head(10).round(4).to_string(index=False))

    errors = evaluate.worst_errors(best_oof)
    errors.to_csv(RESULTS_DIR / "worst_errors.csv", index=False)

    shown = oof[oof["feature_set"].isin(["tmag_only", "catalogue", "lightcurve", "all"])
                & (oof["model"] == best_model)]
    plots.roc_pr(shown, RESULTS_DIR / "roc_pr.png")
    plots.calibration(study, RESULTS_DIR / "calibration.png")
    plots.importance(importance, RESULTS_DIR / "importance.png")
    plots.auc_by_tmag(by_tmag, RESULTS_DIR / "auc_by_tmag.png")
    print(f"\nTables and figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()