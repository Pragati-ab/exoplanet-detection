"""Cadence selection: which rows of a SPOC light curve are usable.

This module is pure NumPy/pandas (no FITS reading), so the rules can be tested on
small hand-made arrays. File reading lives in ``load.py``.

A cadence is usable when ALL of these hold (see docs/STAGE4_NOTES.md, decision 2):
  1. TIME is finite
  2. PDCSAP_FLUX is finite
  3. (QUALITY & bitmask) == 0
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

# lightkurve's default TESS quality bitmask: bits 1, 2, 4, 8, 16, 32, 128, 512, 16384.
# Duplicated here so this module needs no lightkurve import; a test checks it still matches.
QUALITY_BITMASK = 17087


@dataclass(frozen=True)
class CadenceReport:
    """Why cadences were dropped. Reasons are mutually exclusive, checked in this order."""

    sector: int
    n_rows: int
    n_no_time: int  # TIME is NaN
    n_no_flux: int  # TIME valid, PDCSAP_FLUX is NaN
    n_flagged: int  # TIME and PDCSAP_FLUX valid, but (QUALITY & bitmask) > 0
    n_usable: int
    n_usable_bad_err: int  # usable cadences whose PDCSAP_FLUX_ERR is not finite (informational)

    def __post_init__(self) -> None:
        total = self.n_no_time + self.n_no_flux + self.n_flagged + self.n_usable
        if total != self.n_rows:
            raise ValueError(f"Cadence counts do not add up: {total} != {self.n_rows}")

    @property
    def usable_fraction(self) -> float:
        return self.n_usable / self.n_rows if self.n_rows else float("nan")


@dataclass(frozen=True)
class SectorLightCurve:
    """Usable cadences of one sector. Arrays are native-byte-order float64 copies."""

    tic_id: int
    sector: int
    time: np.ndarray  # BTJD
    flux: np.ndarray  # PDCSAP_FLUX, e-/s
    flux_err: np.ndarray  # PDCSAP_FLUX_ERR, e-/s
    crowdsap: float | None
    flfrcsap: float | None

    def __len__(self) -> int:
        return len(self.time)


def usable_mask(
    time: np.ndarray, flux: np.ndarray, quality: np.ndarray, bitmask: int = QUALITY_BITMASK
) -> np.ndarray:
    """True where a cadence is usable: finite time, finite flux, no masked quality bit."""
    return np.isfinite(time) & np.isfinite(flux) & ((quality & bitmask) == 0)


def select_usable(
    *,
    tic_id: int,
    sector: int,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    quality: np.ndarray,
    crowdsap: float | None = None,
    flfrcsap: float | None = None,
    bitmask: int = QUALITY_BITMASK,
) -> tuple[SectorLightCurve, CadenceReport]:
    """Apply the usable-cadence definition; return the kept cadences and an accounting report.

    Inputs may be big-endian (as read from FITS). Outputs are native-order copies, so they
    stay valid after a file is closed and are safe to hand to pandas or scikit-learn.
    """
    time = np.array(time, dtype=np.float64, copy=True)
    flux = np.array(flux, dtype=np.float64, copy=True)
    flux_err = np.array(flux_err, dtype=np.float64, copy=True)
    quality = np.array(quality, dtype=np.int64, copy=True)
    if not len(time) == len(flux) == len(flux_err) == len(quality):
        raise ValueError("time, flux, flux_err and quality must have the same length")

    no_time = ~np.isfinite(time)
    no_flux = ~no_time & ~np.isfinite(flux)
    flagged = ~no_time & ~no_flux & ((quality & bitmask) > 0)
    keep = usable_mask(time, flux, quality, bitmask)

    report = CadenceReport(
        sector=int(sector),
        n_rows=len(time),
        n_no_time=int(no_time.sum()),
        n_no_flux=int(no_flux.sum()),
        n_flagged=int(flagged.sum()),
        n_usable=int(keep.sum()),
        n_usable_bad_err=int((~np.isfinite(flux_err[keep])).sum()),
    )
    curve = SectorLightCurve(
        tic_id=int(tic_id),
        sector=int(sector),
        time=time[keep],
        flux=flux[keep],
        flux_err=flux_err[keep],
        crowdsap=crowdsap,
        flfrcsap=flfrcsap,
    )
    return curve, report


def summarize(reports: list[CadenceReport]) -> pd.DataFrame:
    """One row per sector, sorted by sector number."""
    rows = [{**asdict(r), "usable_%": round(100 * r.usable_fraction, 1)} for r in reports]
    return pd.DataFrame(rows).sort_values("sector").reset_index(drop=True)