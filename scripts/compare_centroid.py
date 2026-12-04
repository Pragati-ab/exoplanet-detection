"""Do centroid features help? Development-set comparison of 'all' against 'all+centroid'.

Uses ONLY the development stars (split.csv), so the hold-out stays untouched until the final
evaluation. Decision rule, fixed before the numbers were seen:

    adopt the centroid features if, for BOTH models (hgb and rf), the paired AUC gain is
    positive in at least 12 of the 15 folds (3 seeds x 5 folds) AND the false-alarm rate at
    90 % recall goes down.

Needs data/processed/features_centroid.csv (scripts/build_centroid_features.py) and split.csv.
Usage:  python scripts/compare_centroid.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from transitlens import config
from transitlens.models import evaluate

SETS = ["all", "all+centroid"]
MODELS = ["hgb", "rf"]
MIN_FOLDS_BETTER = 12


def false_alarm_at_recall(y: np.ndarray, p: np.ndarray, recall: float = 0.90) -> tuple[float, float]:
    """(threshold, false-alarm rate) at the highest threshold that keeps ``recall`` of planets."""
    positives = np.sort(p[y == 1])
    threshold = positives[int(np.floor((1 - recall) * len(positives)))]
    negatives = p[y == 0]
    return float(threshold), float((negatives >= threshold).mean())


def recall_at_false_alarm(y: np.ndarray, p: np.ndarray, rate: float = 0.10) -> float:
    negatives = np.sort(p[y == 0])[::-1]
    k = max(int(np.floor(rate * len(negatives))), 1)
    threshold = negatives[k - 1] + 1e-9
    return float((p[y == 1] >= threshold).mean())


def compare(df: pd.DataFrame, out_dir=None) -> dict[str, pd.DataFrame]:
    metrics, oof = evaluate.cross_validate(
        df, {name: evaluate.FEATURE_SETS[name] for name in SETS}, MODELS
    )
    wide = metrics.pivot_table(index=["model", "seed", "fold"], columns="feature_set", values="auc")
    wide["gain"] = wide["all+centroid"] - wide["all"]
    paired = wide.groupby("model")["gain"].agg(
        mean_gain="mean", std_gain="std", folds_better=lambda g: int((g > 0).sum()), n_folds="size"
    ).reset_index()

    rows = []
    for (model, feature_set), part in oof.groupby(["model", "feature_set"]):
        y, p = part["label"].to_numpy(), part["p"].to_numpy()
        threshold, far = false_alarm_at_recall(y, p)
        bright = part["tmag"].to_numpy() < 11
        rows.append({
            "model": model, "feature_set": feature_set, "threshold_at_90pct_recall": threshold,
            "false_alarm_rate_at_90pct_recall": far,
            "false_alarm_rate_bright_tmag_lt_11": float((p[bright & (y == 0)] >= threshold).mean()),
            "recall_at_10pct_false_alarms": recall_at_false_alarm(y, p, 0.10),
            "recall_at_5pct_false_alarms": recall_at_false_alarm(y, p, 0.05),
        })
    operating = pd.DataFrame(rows)

    decision = []
    for model in MODELS:
        gain = paired[paired["model"] == model].iloc[0]
        far = operating[operating["model"] == model].set_index("feature_set")[
            "false_alarm_rate_at_90pct_recall"]
        decision.append({
            "model": model, "mean_auc_gain": gain["mean_gain"], "folds_better": gain["folds_better"],
            "far_all": far["all"], "far_centroid": far["all+centroid"],
            "auc_rule_met": gain["folds_better"] >= MIN_FOLDS_BETTER,
            "far_lower": far["all+centroid"] < far["all"],
        })
    decision = pd.DataFrame(decision)
    result = {"paired_auc": paired, "operating_points": operating, "decision": decision,
              "summary": evaluate.summarize(metrics, oof)}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, table in result.items():
            table.to_csv(out_dir / f"centroid_{name}.csv", index=False)
    return result


def main() -> None:
    pd.set_option("display.width", 220)
    raw = pd.read_csv(config.PROCESSED_DIR / "features_centroid.csv")
    split = pd.read_csv(config.PROCESSED_DIR / "split.csv")
    df = evaluate.prepare(raw)
    df = df[df["tid"].isin(set(split.loc[split["split"] == "dev", "tid"]))].reset_index(drop=True)
    have = df["centroid_shift_sigma"].notna()
    print(f"dev: {len(df)} signals, {df['tid'].nunique()} stars, "
          f"{int(have.sum())} ({100 * have.mean():.1f} %) with centroid features")
    if have.mean() < 0.9:
        print("WARNING: under 90 % of dev signals have centroid features; was the build finished?")
    result = compare(df, config.PROJECT_ROOT / "results" / "centroid")
    for name, table in result.items():
        print(f"\n=== {name} ===")
        print(table.round(4).to_string(index=False))
    adopt = bool(result["decision"]["auc_rule_met"].all() and result["decision"]["far_lower"].sum()
                 > len(MODELS) / 2)
    print("\nRULE:", "centroid features adopted" if adopt else "centroid features NOT adopted")
    print("Written to results/centroid/")


if __name__ == "__main__":
    main()