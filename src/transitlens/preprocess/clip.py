"""Upward-only sigma clipping of detrended flux.

Flares, cosmic-ray hits and detector glitches add light; transits only remove it. Clipping
only points far ABOVE the detrended level therefore cannot remove a transit, however deep.
Points below the level are never touched here.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from transitlens.preprocess.detrend import DetrendedSector

DEFAULT_CLIP_SIGMA = 5.0  # about one point in 3.5 million for Gaussian noise


def clip_upward(det: DetrendedSector, n_sigma: float = DEFAULT_CLIP_SIGMA) -> DetrendedSector:
    """Remove cadences more than ``n_sigma`` robust sigmas above the median detrended flux.

    Sigma is 1.4826 x the median absolute deviation, so transits (a minority of low points)
    hardly inflate it. Returns a new ``DetrendedSector`` with consistent arrays and segment
    bounds; ``n_clipped`` counts the removed cadences. The input is not modified.
    """
    if n_sigma <= 0:
        raise ValueError("n_sigma must be positive")
    if len(det) == 0:
        return det
    center = np.median(det.flux)
    sigma = 1.4826 * np.median(np.abs(det.flux - center))
    if sigma == 0:
        return det  # no scatter at all, nothing is an outlier
    keep = det.flux <= center + n_sigma * sigma
    if keep.all():
        return det

    bounds: list[tuple[int, int]] = []
    position = 0
    for start, stop in det.segments:
        n_kept = int(keep[start:stop].sum())
        if n_kept > 0:
            bounds.append((position, position + n_kept))
            position += n_kept
    return replace(
        det,
        time=det.time[keep],
        flux=det.flux[keep],
        flux_err=det.flux_err[keep],
        trend=det.trend[keep],
        edge_distance=det.edge_distance[keep],
        segments=tuple(bounds),
        n_clipped=det.n_clipped + int((~keep).sum()),
    )