"""Diagnostics for detrended light curves."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EdgeOffsets:
    head_ppm: float  # median flux in the first edge_days minus the interior median, in ppm
    tail_ppm: float  # same for the last edge_days
    n_head: int  # cadences used (after dropping points far below the interior median)
    n_tail: int


def _clipped_reference(
    flux: np.ndarray, interior: np.ndarray, clip_sigma: float
) -> tuple[np.ndarray, float]:
    """Mask of cadences not far below the interior median, and the clipped interior median.

    Points more than ``clip_sigma`` robust sigmas below the interior median (deep transits)
    are excluded so they do not leak into comparisons of medians.
    """
    center = np.median(flux[interior])
    sigma = 1.4826 * np.median(np.abs(flux[interior] - center))
    keep = flux >= center - clip_sigma * sigma
    return keep, float(np.median(flux[interior & keep]))


def edge_offsets(
    time: np.ndarray,
    flux: np.ndarray,
    edge_days: float = 0.25,
    clip_sigma: float = 4.0,
    min_points: int = 20,
) -> EdgeOffsets | None:
    """Is the flux biased near the ends of a segment, where the median window is truncated?

    Compares the median flux of the first and last ``edge_days`` with the median of the rest.
    The clipping described in ``_clipped_reference`` makes the check meaningful for deep
    transits only (depth well above ``clip_sigma`` x the point-to-point scatter), which is
    the case for the hot-Jupiter test star.

    Returns None when a group has too few cadences.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if time.size == 0:
        return None
    head = time < time[0] + edge_days
    tail = time > time[-1] - edge_days
    interior = ~(head | tail)
    if interior.sum() < 5 * min_points:
        return None

    keep, reference = _clipped_reference(flux, interior, clip_sigma)
    head_sel, tail_sel = head & keep, tail & keep
    if head_sel.sum() < min_points or tail_sel.sum() < min_points:
        return None
    return EdgeOffsets(
        head_ppm=float(1e6 * (np.median(flux[head_sel]) - reference)),
        tail_ppm=float(1e6 * (np.median(flux[tail_sel]) - reference)),
        n_head=int(head_sel.sum()),
        n_tail=int(tail_sel.sum()),
    )


def chunk_offsets(
    time: np.ndarray,
    flux: np.ndarray,
    chunk_days: float = 0.25,
    edge_days: float = 0.25,
    clip_sigma: float = 4.0,
    min_points: int = 20,
) -> np.ndarray:
    """Control for ``edge_offsets``: the same statistic for chunks away from the edges.

    Splits the interior (everything except the first and last ``edge_days``) into
    consecutive chunks of ``chunk_days`` and returns each chunk's median flux minus the
    clipped interior median, in ppm. If these scatter as much as the edge offsets, the
    edges are not special: the spread is just the light curve's correlated noise.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if time.size == 0:
        return np.array([])
    interior = (time >= time[0] + edge_days) & (time <= time[-1] - edge_days)
    if interior.sum() < 5 * min_points:
        return np.array([])

    keep, reference = _clipped_reference(flux, interior, clip_sigma)
    chunk_id = np.floor((time - time[interior][0]) / chunk_days).astype(int)
    offsets = []
    for k in np.unique(chunk_id[interior]):
        selected = interior & keep & (chunk_id == k)
        if selected.sum() >= min_points:
            offsets.append(1e6 * (np.median(flux[selected]) - reference))
    return np.array(offsets)