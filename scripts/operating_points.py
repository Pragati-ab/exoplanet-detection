"""Hold-out operating points: what a threshold on the planet-likeness score buys and costs.

Reads results/final/test_predictions.csv and writes results/final/operating_points.csv.
Usage:  python scripts/operating_points.py [predictions.csv] [out.csv]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROB_CANDIDATES = ["p_all", "p_calibrated", "p_cal", "p_platt", "p", "prob", "proba"]


def pick_probability(df: pd.DataFrame) -> str:
    for name in PROB_CANDIDATES:
        if name in df.columns:
            return name
    raise SystemExit(f"No probability column found. Columns are: {list(df.columns)}")


def at_threshold(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    flagged = p >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    tn = int((~flagged & (y == 0)).sum())
    return {
        "threshold": round(float(threshold), 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else np.nan,
        "flagged_fraction": float(flagged.mean()),
    }


def main(pred_path: Path, out_path: Path) -> None:
    df = pd.read_csv(pred_path)
    column = pick_probability(df)
    y, p = df["label"].to_numpy().astype(int), df[column].to_numpy()
    print(f"{len(df)} signals, probability column '{column}', "
          f"{int(y.sum())} positive / {int((y == 0).sum())} negative")

    rows = [{"rule": f"threshold {t:.2f}", **at_threshold(y, p, t)}
            for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    negatives = np.sort(p[y == 0])[::-1]
    for fpr in (0.05, 0.10, 0.20):  # threshold that lets through this share of false alarms
        k = max(int(np.floor(fpr * len(negatives))), 1)
        rows.append({"rule": f"false-alarm rate <= {fpr:.0%}",
                     **at_threshold(y, p, negatives[k - 1] + 1e-9)})
    positives = np.sort(p[y == 1])
    for recall in (0.90, 0.95):  # highest threshold that still keeps this share of planets
        k = int(np.floor((1 - recall) * len(positives)))
        rows.append({"rule": f"recall >= {recall:.0%}", **at_threshold(y, p, positives[k])})

    table = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    print(f"\nwritten to {out_path}")


if __name__ == "__main__":
    root = Path("results/final")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "test_predictions.csv",
         Path(sys.argv[2]) if len(sys.argv) > 2 else root / "operating_points.csv")