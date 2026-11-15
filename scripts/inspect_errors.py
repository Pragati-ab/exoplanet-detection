"""Show the measured features of the most confidently misclassified hold-out signals.

Usage:
    python scripts/inspect_errors.py
"""
from __future__ import annotations

import pandas as pd

from transitlens import config

COLUMNS = [
    "toi", "tfopwg_disp", "p_all", "snr", "snr_null_z", "n_transits", "depth_ppm",
    "odd_even_sigma", "secondary_snr", "depth_chi2_red", "shape_ratio", "duration_ratio",
    "crowdsap", "period_d",
]


def main() -> None:
    errors = pd.read_csv(config.PROJECT_ROOT / "results" / "final" / "test_worst_errors.csv")
    features = pd.read_csv(config.PROCESSED_DIR / "features.csv")
    merged = errors[["tid", "toi", "p_all"]].merge(features, on=["tid", "toi"], how="left")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    wrong_high = merged[merged["label"] == 0]
    missed = merged[merged["label"] == 1]
    print(f"\nNon-planets scored high ({len(wrong_high)}):")
    print(wrong_high[COLUMNS].round(2).to_string(index=False))
    print(f"\nPlanets scored low ({len(missed)}):")
    print(missed[COLUMNS].round(2).to_string(index=False))

    ok = features[features["usable"].astype(bool)]
    print("\nMedians over all usable signals, by true label, for comparison:")
    print(ok.groupby("label")[COLUMNS[3:]].median().round(2).to_string())


if __name__ == "__main__":
    main()