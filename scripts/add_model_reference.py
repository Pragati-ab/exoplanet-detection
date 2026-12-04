"""Store the typical value of each model feature in the saved model, for the explanations.

The explanation of a probability compares a signal's measurements with typical ones. "Typical" is
the median over the recovered TOI signals the model was trained on. Run once after the final
model is trained (final_blind_evaluation.py also needs this re-run if it re-saves the model).

Usage:  python scripts/add_model_reference.py
"""
from __future__ import annotations

import joblib
import pandas as pd

from transitlens import config
from transitlens.pipeline import analyse


def main() -> None:
    path = analyse.DEFAULT_MODEL_PATH
    bundle = joblib.load(path)
    df = pd.read_csv(config.PROCESSED_DIR / "blind_features.csv")
    df = df[df["recovered"].eq(True) & df["usable"].eq(True)]
    reference = {f: float(df[f].median()) for f in bundle["features"]}
    bundle["reference"] = reference
    joblib.dump(bundle, path)
    print(f"Added typical values of {len(reference)} features (from {len(df)} signals) to {path}")
    for name, value in reference.items():
        print(f"  {name:24s} {value:.4g}")


if __name__ == "__main__":
    main()
