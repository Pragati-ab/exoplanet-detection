"""Which measurements pushed one signal's planet-likeness probability up or down (FR6).

For each feature, the signal is re-scored with that one feature replaced by its typical value
(the median over the training signals) and the change in probability is reported:

    effect = p(signal as measured) - p(signal with this feature at its typical value)

A positive effect means this measurement raised the probability; a negative one lowered it.
It needs only the model's ``predict_proba``, so it works for any model. It is an
approximation, not SHAP: effects need not add up to the total, because the features interact and
several (period, depth, SNR) are correlated, so replacing one alone can understate its role.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

LABELS = {
    "snr": "transit signal-to-noise", "n_transits": "number of transits",
    "odd_even_sigma": "odd/even depth difference", "secondary_snr": "dip at phase 0.5",
    "secondary_depth_ratio": "phase-0.5 depth relative to the transit",
    "shape_ratio": "transit shape (U vs V)", "duration_ratio": "duration vs expectation",
    "snr_null_z": "strength against shuffled data", "period_d": "orbital period",
    "depth_ppm": "transit depth", "duration_h": "transit duration", "tmag": "star brightness",
    "teff": "star temperature", "logg": "star surface gravity", "rad": "star radius",
    "edge_frac_in": "transits near data gaps", "crowdsap": "contamination by nearby stars",
}


def label(feature: str) -> str:
    return LABELS.get(feature, feature.replace("_", " "))


def _probability(output) -> np.ndarray:
    values = np.asarray(output, dtype=float)
    return values[:, -1] if values.ndim == 2 else values


def explain_row(
    score: Callable[[pd.DataFrame], np.ndarray], row: pd.DataFrame, features: Sequence[str],
    reference: dict[str, float], top: int = 5,
) -> dict:
    """Effect of every feature on one signal (``row`` has exactly one row)."""
    if len(row) != 1:
        raise ValueError("explain_row takes exactly one signal")
    usable = [f for f in features if f in row.columns and f in reference
              and math.isfinite(float(reference[f]))]
    frames = [row]
    for feature in usable:
        changed = row.copy()
        changed[feature] = float(reference[feature])
        frames.append(changed)
    typical = row.copy()
    for feature in usable:
        typical[feature] = float(reference[feature])
    probability = _probability(score(pd.concat([*frames, typical], ignore_index=True)))
    full, typical_p = float(probability[0]), float(probability[-1])
    rows = []
    for feature, p in zip(usable, probability[1:-1], strict=True):
        value = float(row.iloc[0][feature])
        rows.append({
            "feature": feature, "label": label(feature),
            "value": value if math.isfinite(value) else None,
            "typical": float(reference[feature]), "effect": full - float(p),
        })
    rows.sort(key=lambda r: abs(r["effect"]), reverse=True)
    return {"probability": full, "typical_probability": typical_p, "effects": rows[:top]}


def describe(effect: dict) -> str:
    """One plain sentence for one feature effect."""
    direction = "raises" if effect["effect"] > 0 else "lowers"
    value = "not measured" if effect["value"] is None else f"{effect['value']:.3g}"
    return (f"{effect['label']} ({value}; typical {effect['typical']:.3g}) {direction} the "
            f"probability by {abs(effect['effect']) * 100:.1f} points")