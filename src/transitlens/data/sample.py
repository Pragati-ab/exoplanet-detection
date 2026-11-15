"""Choose the labelled TOIs used for training and find which stars have 2-min SPOC data.

Pure pandas/NumPy: the MAST query itself lives in ``scripts/build_sample.py``.

Label policy (docs/PROJECT_SCOPE.md): CP and KP are positive, FP and FA are negative. PC, APC
and unlabelled TOIs are unresolved and are not used for training.
"""
from __future__ import annotations

from itertools import zip_longest

import numpy as np
import pandas as pd

LABELS = {"CP": 1, "KP": 1, "FP": 0, "FA": 0}
EPHEMERIS = ["pl_orbper", "pl_tranmid", "pl_trandurh"]  # needed to fold the light curve
STELLAR = ["st_tmag", "st_teff", "st_logg", "st_rad"]  # TIC values: allowed as features
# pl_trandep is kept for sanity checks only and is renamed so it is not used as a feature.
REFERENCE_DEPTH = "ref_depth_ppm"


def select_labelled(toi_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rows with a CP/KP/FP/FA label and a usable ephemeris, plus counts of what was dropped."""
    required = ["tid", "toi", "tfopwg_disp", "pl_trandep", *EPHEMERIS]
    missing = [column for column in required if column not in toi_df.columns]
    if missing:
        raise ValueError(f"TOI table lacks columns {missing}")

    df = toi_df[toi_df["tfopwg_disp"].isin(LABELS)].copy()
    n_labelled = len(df)
    for column in EPHEMERIS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    usable = (df["pl_orbper"] > 0) & np.isfinite(df["pl_tranmid"]) & (df["pl_trandurh"] > 0)
    n_no_ephemeris = int((~usable).sum())
    df = df[usable].rename(columns={"pl_trandep": REFERENCE_DEPTH})

    df["tid"] = df["tid"].astype(int)
    df["label"] = df["tfopwg_disp"].map(LABELS).astype(int)
    keep = ["toi", "tid", "tfopwg_disp", "label", *EPHEMERIS, REFERENCE_DEPTH]
    keep += [c for c in [*STELLAR, "sectors"] if c in df.columns]
    counts = {"n_labelled": n_labelled, "n_no_ephemeris": n_no_ephemeris, "n_selected": len(df)}
    return df[keep].reset_index(drop=True), counts


def parse_availability(
    obs: pd.DataFrame, exptime_range: tuple[float, float] = (119.0, 121.0)
) -> pd.DataFrame:
    """From a MAST observation table: per TIC, the sectors that have SPOC 2-min light curves."""
    required = {"target_name", "sequence_number", "t_exptime"}
    missing = required - set(obs.columns)
    if missing:
        raise ValueError(f"MAST table lacks columns {sorted(missing)}; has {sorted(obs.columns)}")

    df = obs.copy()
    exposure = pd.to_numeric(df["t_exptime"], errors="coerce")
    df = df[(exposure >= exptime_range[0]) & (exposure <= exptime_range[1])]
    if "provenance_name" in df.columns:
        df = df[df["provenance_name"].astype(str).str.upper() == "SPOC"]
    digits = df["target_name"].astype(str).str.extract(r"(\d+)")[0]
    df = df.assign(tid=digits).dropna(subset=["tid"])
    df["tid"] = df["tid"].astype(np.int64)
    df["sequence_number"] = pd.to_numeric(df["sequence_number"], errors="coerce")
    df = df.dropna(subset=["sequence_number"])

    rows = [
        {"tid": int(tid), "sectors_2min": sorted({int(s) for s in group["sequence_number"]})}
        for tid, group in df.groupby("tid")
    ]
    result = pd.DataFrame(rows, columns=["tid", "sectors_2min"])
    result["n_sectors_2min"] = result["sectors_2min"].map(len)
    return result


def attach_availability(sample: pd.DataFrame, availability: pd.DataFrame) -> pd.DataFrame:
    """Add n_sectors_2min (0 if none) and sectors_2min (comma-separated text) to the sample."""
    merged = sample.merge(availability, on="tid", how="left")
    merged["n_sectors_2min"] = merged["n_sectors_2min"].fillna(0).astype(int)
    merged["sectors_2min"] = merged["sectors_2min"].map(
        lambda sectors: ",".join(str(s) for s in sectors) if isinstance(sectors, list) else ""
    )
    return merged


def summarize(sample: pd.DataFrame, mb_per_sector: float = 2.0) -> dict[str, float]:
    """Counts of signals and stars with 2-min data, by class, and a rough download size."""
    have = sample[sample["n_sectors_2min"] > 0]
    stars = have.drop_duplicates("tid")
    return {
        "signals_total": len(sample),
        "signals_with_data": len(have),
        "positive_signals": int((have["label"] == 1).sum()),
        "negative_signals": int((have["label"] == 0).sum()),
        "stars_with_data": len(stars),
        "total_sectors": int(stars["n_sectors_2min"].sum()),
        "estimated_download_gb": round(stars["n_sectors_2min"].sum() * mb_per_sector / 1000, 1),
    }


def download_order(sample: pd.DataFrame, seed: int = 0) -> list[int]:
    """TIC IDs ordered so that any prefix is about half positive-signal and half negative stars.

    Stars with both labels are shared out alternately between the two lists. Stopping the
    download early therefore still leaves a class-balanced subset.
    """
    extremes = sample.groupby("tid")["label"].agg(["min", "max"])
    rng = np.random.default_rng(seed)

    def shuffled(index: pd.Index) -> list[int]:
        tids = [int(t) for t in index]
        rng.shuffle(tids)
        return tids

    positive = shuffled(extremes.index[extremes["min"] == 1])
    negative = shuffled(extremes.index[extremes["max"] == 0])
    mixed = shuffled(extremes.index[(extremes["min"] == 0) & (extremes["max"] == 1)])
    positive += mixed[0::2]
    negative += mixed[1::2]

    order: list[int] = []
    for pair in zip_longest(positive, negative):
        order.extend(tid for tid in pair if tid is not None)
    return order