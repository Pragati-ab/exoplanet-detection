"""Hold-out evaluation and the final saved model.

Steps: (1) reserve ~20 % of stars once; (2) compare models and feature sets by cross-validation
on the other stars only; (3) tune and choose by CV AUC; (4) calibrate; (5) score the
reserved stars ONCE; (6) refit on all data and save the model.

Usage:
    python scripts/final_evaluation.py
Takes roughly 15-25 minutes.
"""
from __future__ import annotations

import json
import sys

import joblib
import pandas as pd
import sklearn

from transitlens import config
from transitlens.models import evaluate, final

OUT = config.PROJECT_ROOT / "results" / "final"
BASELINES = ["tmag_only", "catalogue", "lightcurve+systematics", "all"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    raw = pd.read_csv(config.PROCESSED_DIR / "features.csv")
    df = evaluate.prepare(raw)

    split_path = config.PROCESSED_DIR / "split.csv"
    if split_path.exists():
        split = pd.read_csv(split_path)
        if set(df["tid"]) - set(split["tid"]):
            sys.exit("features.csv has stars missing from split.csv. Delete split.csv only if "
                     "you are starting a new experiment, since that redraws the test set.")
        test_tids = set(split.loc[split["split"] == "test", "tid"])
    else:
        test_tids = final.holdout_tids(df)
        stars = sorted(df["tid"].unique())
        pd.DataFrame({"tid": stars,
                      "split": ["test" if t in test_tids else "dev" for t in stars]}
                     ).to_csv(split_path, index=False)
    is_test = df["tid"].isin(test_tids)
    dev, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    for name, part in (("dev", dev), ("test", test)):
        print(f"{name}: {len(part)} signals, {part['tid'].nunique()} stars, "
              f"{int(part['label'].sum())} positive / {int((1 - part['label']).sum())} negative")

    # ---- dev only: feature-set and model comparison (includes the n_sectors ablation)
    metrics, oof = evaluate.cross_validate(dev, evaluate.FEATURE_SETS, evaluate.MODELS)
    summary = evaluate.summarize(metrics, oof)
    summary.to_csv(OUT / "dev_cv_summary.csv", index=False)
    print("\n=== DEV cross-validation (3 seeds x 5 folds) ===")
    print(summary.round(3).to_string(index=False))

    # ---- dev only: choose the model by CV AUC on the 'all' feature set
    columns = evaluate.FEATURE_SETS["all"]
    results = []
    for model_name, params in final.candidates():
        mean, std = final.cv_auc(dev, columns, model_name, params)
        results.append({"model": model_name, "params": json.dumps(params),
                        "cv_auc": mean, "cv_auc_std": std})
    tuning = pd.DataFrame(results).sort_values("cv_auc", ascending=False)
    tuning.to_csv(OUT / "dev_model_selection.csv", index=False)
    print("\n=== DEV model selection (top 6 by CV AUC) ===")
    print(tuning.head(6).round(4).to_string(index=False))
    best = tuning.iloc[0]
    model_name, params = best["model"], json.loads(best["params"])
    print(f"\nChosen: {model_name} {params}")

    # ---- the hold-out, scored once per feature set with the chosen model type
    rows, test_pred = [], test[["tid", "toi", "tfopwg_disp", "label", "tmag"]].copy()
    for set_name in BASELINES:
        cols = evaluate.FEATURE_SETS[set_name]
        cm = final.fit_calibrated(dev, cols, model_name, params)
        p_raw, p_cal = cm.predict_raw(test), cm.predict_proba(test)
        test_pred[f"p_{set_name}"] = p_cal
        rows.append({"feature_set": set_name, "probabilities": "raw",
                     **final.report(test["label"], p_raw, test["tid"])})
        rows.append({"feature_set": set_name, "probabilities": "calibrated",
                     **final.report(test["label"], p_cal, test["tid"])})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "test_metrics.csv", index=False)
    test_pred.to_csv(OUT / "test_predictions.csv", index=False)
    print("\n=== HOLD-OUT test (scored once; 95 % intervals resample stars) ===")
    print(table.round(3).to_string(index=False))

    y, p = test["label"].to_numpy(), test_pred["p_all"].to_numpy()
    print("\n=== thresholds, calibrated probability, 'all' features ===")
    print(final.threshold_table(y, p).round(3).to_string(index=False))

    bins = evaluate.metrics_by_bin(
        pd.DataFrame({"label": y, "p": p, "tmag": test["tmag"].to_numpy()}), min_per_class=10)
    bins.to_csv(OUT / "test_auc_by_tmag.csv", index=False)
    print("\n=== test AUC by Tmag ===")
    print(bins.round(3).to_string(index=False))

    print("\n=== test AUC by planet label type (positives of that type vs all negatives) ===")
    for disposition in ("CP", "KP"):
        keep = (test["tfopwg_disp"] == disposition) | (test["label"] == 0)
        sub = test[keep]
        stats = final.report(sub["label"], test_pred.loc[keep, "p_all"], sub["tid"], n_boot=500)
        print(f"{disposition} vs FP/FA: n={stats['n']}, AUC {stats['auc']:.3f} "
              f"({stats['auc_lo']:.3f}-{stats['auc_hi']:.3f})")

    # ---- final model on all data, saved for the dashboard
    cm = final.fit_calibrated(df, columns, model_name, params)
    joblib.dump({"model": cm, "features": columns, "model_name": model_name, "params": params,
                 "n_train": len(df), "sklearn": sklearn.__version__,
                 "note": "trained on all labelled signals after hold-out evaluation"},
                config.PROJECT_ROOT / "results" / "transitlens_model.joblib")
    print("\nSaved results/transitlens_model.joblib and tables in results/final/")


if __name__ == "__main__":
    main()