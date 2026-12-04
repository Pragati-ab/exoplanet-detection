"""Final evaluation of BLIND mode: the model the application will use (TIC ID in, no catalogue).

Same discipline as scripts/final_evaluation.py:
  1. the hold-out stars are the ones already marked "test" in split.csv;
  2. the model and its settings are chosen by cross-validation on the "dev" stars only;
  3. the choice is calibrated on dev, then the hold-out is scored ONCE;
  4. the chosen configuration is refit on all recovered signals and saved.

Training rows are the catalogue signals whose period BLS recovered (same period or a simple
multiple), with the 22 features measured at the BLS ephemeris. The catalogue period is not a
feature. Signals BLS did not recover have no blind features and are reported as unrecovered.
The hold-out was already scored once for the catalogue-ephemeris model; the paper must say
that it has now been scored for two models.

Needs: blind_features.csv (scripts/run_blind.py), split.csv, and results/final/test_predictions.csv
(for the catalogue-model reference on the same signals). Takes about 15-20 minutes.
Usage:  python scripts/final_blind_evaluation.py
"""
from __future__ import annotations

import json

import joblib
import pandas as pd
import sklearn

from transitlens import config
from transitlens.models import evaluate, final

OUT = config.PROJECT_ROOT / "results" / "final_blind"
FEATURES = evaluate.FEATURE_SETS["all"]  # the 22 features, measured at the BLS ephemeris


def load_blind(path) -> pd.DataFrame:
    """Recovered, measurable signals with their blind features (clean types, integer label)."""
    raw = pd.read_csv(path)
    keep = raw["recovered"].eq(True) & raw["usable"].eq(True)
    return evaluate.prepare(raw[keep].assign(usable=True))


def split_by_star(df: pd.DataFrame, split: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_tids = set(split.loc[split["split"] == "test", "tid"])
    is_test = df["tid"].isin(test_tids)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def recovery_on(blind_all: pd.DataFrame, tids: set) -> dict:
    part = blind_all[blind_all["tid"].isin(tids)]
    got = part["recovered"].eq(True)
    same = got & part["match_relation"].eq("same")
    return {"signals": len(part), "recovered": int(got.sum()), "same_period": int(same.sum()),
            "recovered_fraction": float(got.mean()), "same_period_fraction": float(same.mean())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    raw = pd.read_csv(config.PROCESSED_DIR / "blind_features.csv")
    split = pd.read_csv(config.PROCESSED_DIR / "split.csv")
    df = load_blind(config.PROCESSED_DIR / "blind_features.csv")
    dev, test = split_by_star(df, split)
    test_tids = set(split.loc[split["split"] == "test", "tid"])
    for name, part in (("dev", dev), ("test", test)):
        print(f"{name}: {len(part)} recovered signals, {part['tid'].nunique()} stars, "
              f"{int(part['label'].sum())} positive / {int((1 - part['label']).sum())} negative")
    recovery = pd.DataFrame([
        {"split": "dev", **recovery_on(raw, set(split.loc[split["split"] == "dev", "tid"]))},
        {"split": "test", **recovery_on(raw, test_tids)},
    ])
    recovery.to_csv(OUT / "recovery.csv", index=False)
    print("\n=== how many catalogue signals BLS recovered ===")
    print(recovery.round(3).to_string(index=False))

    # ---- dev only: choose the model by CV AUC on the blind 22 features
    results = []
    for model_name, params in final.candidates():
        mean, std = final.cv_auc(dev, FEATURES, model_name, params)
        results.append({"model": model_name, "params": json.dumps(params),
                        "cv_auc": mean, "cv_auc_std": std})
    tuning = pd.DataFrame(results).sort_values("cv_auc", ascending=False)
    tuning.to_csv(OUT / "dev_model_selection.csv", index=False)
    print("\n=== DEV model selection, blind features (top 6 by CV AUC) ===")
    print(tuning.head(6).round(4).to_string(index=False))
    best = tuning.iloc[0]
    model_name, params = best["model"], json.loads(best["params"])
    print(f"\nChosen: {model_name} {params}")

    # ---- the hold-out, scored once
    cm = final.fit_calibrated(dev, FEATURES, model_name, params)
    p_raw, p_cal = cm.predict_raw(test), cm.predict_proba(test)
    rows = [
        {"probabilities": "raw", **final.report(test["label"], p_raw, test["tid"])},
        {"probabilities": "calibrated", **final.report(test["label"], p_cal, test["tid"])},
    ]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "test_metrics.csv", index=False)
    pred = test[["tid", "toi", "tfopwg_disp", "label", "tmag", "match_relation"]].copy()
    pred["p_blind"] = p_cal
    reference = pd.read_csv(config.PROJECT_ROOT / "results" / "final" / "test_predictions.csv")
    pred = pred.merge(reference[["toi", "tid", "p_all"]].rename(columns={"p_all": "p_catalogue"}),
                      on=["toi", "tid"], how="left")
    pred.to_csv(OUT / "test_predictions.csv", index=False)
    print("\n=== HOLD-OUT, blind mode (scored once; 95 % intervals resample stars) ===")
    print(table.round(3).to_string(index=False))

    both = pred.dropna(subset=["p_catalogue"])
    ref_rows = [
        {"model": name, **final.report(both["label"], both[col], both["tid"], n_boot=500)}
        for name, col in (("blind", "p_blind"), ("catalogue (existing model)", "p_catalogue"))
    ]
    reference_table = pd.DataFrame(ref_rows)
    reference_table.to_csv(OUT / "test_blind_vs_catalogue_same_signals.csv", index=False)
    print("\n=== the same hold-out signals, blind against the catalogue-ephemeris model ===")
    print(reference_table.round(3).to_string(index=False))

    y, p = test["label"].to_numpy(), pred["p_blind"].to_numpy()
    thresholds = final.threshold_table(y, p)
    thresholds.to_csv(OUT / "test_thresholds.csv", index=False)
    print("\n=== thresholds, calibrated blind probability ===")
    print(thresholds.round(3).to_string(index=False))

    for relation, mask in (("same period", pred["match_relation"] == "same"),
                           ("half/double/other", pred["match_relation"] != "same")):
        sub = pred[mask]
        if sub["label"].nunique() == 2 and len(sub) > 20:
            stats = final.report(sub["label"], sub["p_blind"], sub["tid"], n_boot=500)
            print(f"{relation}: n={stats['n']}, AUC {stats['auc']:.3f} "
                  f"({stats['auc_lo']:.3f}-{stats['auc_hi']:.3f})")

    bins = evaluate.metrics_by_bin(
        pd.DataFrame({"label": y, "p": p, "tmag": test["tmag"].to_numpy()}), min_per_class=10)
    bins.to_csv(OUT / "test_auc_by_tmag.csv", index=False)
    print("\n=== hold-out AUC by Tmag ===")
    print(bins.round(3).to_string(index=False))

    # ---- refit on every recovered signal and save for the application
    cm_all = final.fit_calibrated(df, FEATURES, model_name, params)
    joblib.dump({"model": cm_all, "features": FEATURES, "model_name": model_name, "params": params,
                 "mode": "blind", "n_train": len(df), "sklearn": sklearn.__version__,
                 "note": "22 features at the BLS ephemeris, trained on recovered TOI signals"},
                config.PROJECT_ROOT / "results" / "transitlens_blind_model.joblib")
    print("\nSaved results/transitlens_blind_model.joblib and tables in results/final_blind/")


if __name__ == "__main__":
    main()
