"""Per-sector normalisation: divide by the sector's median flux.

This only sets the scale (sector median == 1). The scale is kept, so the original
flux in e-/s is always recoverable as ``flux * scale``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from transitlens.preprocess.cadences import SectorLightCurve


@dataclass(frozen=True)
class NormalisedSector:
    tic_id: int
    sector: int
    time: np.ndarray  # BTJD
    flux: np.ndarray  # relative flux, sector median == 1
    flux_err: np.ndarray  # relative flux error
    scale: float  # sector median PDCSAP flux in e-/s

    def __len__(self) -> int:
        return len(self.time)


def normalise_sector(curve: SectorLightCurve) -> NormalisedSector:
    """Divide flux and flux errors by the sector median. The input is not modified."""
    if len(curve) == 0:
        raise ValueError("cannot normalise an empty light curve")
    scale = float(np.median(curve.flux))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"sector median flux must be positive and finite, got {scale}")
    return NormalisedSector(
        tic_id=curve.tic_id,
        sector=curve.sector,
        time=curve.time.copy(),
        flux=curve.flux / scale,
        flux_err=curve.flux_err / scale,
        scale=scale,
    )