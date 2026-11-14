"""TOI catalogue access via dated snapshots of the NASA Exoplanet Archive TOI table.

The table is updated about weekly, so labels must be derived from a saved snapshot to
be reproducible.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import requests

from transitlens import config

TOI_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    "?query=select+*+from+toi&format=csv"
)
REQUIRED_COLUMNS = [
    "toi", "toipfx", "tid", "tfopwg_disp",
    "pl_orbper", "pl_trandep", "pl_trandurh", "st_tmag",
]
SUMMARY_COLUMNS = ["toi", "tfopwg_disp", "pl_orbper", "pl_trandep", "pl_trandurh", "st_tmag"]


def _validate(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"TOI table is missing expected columns {missing}. "
            f"Columns present: {sorted(df.columns)}"
        )


def fetch_toi_snapshot(force: bool = False) -> Path:
    """Download today's TOI snapshot (once per day unless force=True)."""
    config.ensure_dirs()
    path = config.EXTERNAL_DIR / f"toi_{dt.date.today().isoformat()}.csv"
    if path.exists() and not force:
        return path
    response = requests.get(TOI_TAP_URL, timeout=120)
    response.raise_for_status()
    partial = path.with_suffix(".part")
    partial.write_bytes(response.content)
    try:
        _validate(pd.read_csv(partial))  # never accept a snapshot we cannot use
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def latest_snapshot() -> Path:
    snapshots = sorted(config.EXTERNAL_DIR.glob("toi_*.csv"))
    if not snapshots:
        raise FileNotFoundError("No TOI snapshot found. Run fetch_toi_snapshot() first.")
    return snapshots[-1]


def load_toi_catalogue(path: Path | None = None) -> pd.DataFrame:
    path = path or latest_snapshot()
    df = pd.read_csv(path)
    _validate(df)
    df.attrs["snapshot"] = path.name
    return df


def tic_for_toi(df: pd.DataFrame, toi: float | str) -> int:
    """Map a TOI number (e.g. 700 or 700.01) to the TIC ID of its host star."""
    prefix = int(float(toi))
    tics = df.loc[df["toipfx"] == prefix, "tid"].dropna().unique()
    if len(tics) == 0:
        raise KeyError(f"TOI-{prefix} not found in snapshot {df.attrs.get('snapshot', '?')}")
    if len(tics) > 1:
        raise ValueError(f"TOI-{prefix} maps to several TIC IDs: {list(tics)}")
    return int(tics[0])


def tois_for_tic(df: pd.DataFrame, tic_id: int) -> pd.DataFrame:
    """All catalogued TOIs for a star: the cross-match used later as a vetting check."""
    return df.loc[df["tid"] == int(tic_id), SUMMARY_COLUMNS].sort_values("toi")