"""Split a light curve into segments of contiguous data at large time gaps.

Detrending must never average across a long gap: instrumental behaviour changes across it
(for example the pointing and thermal settling at the start of each spacecraft orbit), so
each segment is detrended on its own.
"""
from __future__ import annotations

import numpy as np

DEFAULT_MAX_GAP_DAYS = 0.5


def find_segments(
    time: np.ndarray, max_gap: float = DEFAULT_MAX_GAP_DAYS
) -> list[tuple[int, int]]:
    """Return one ``(start, stop)`` index pair per segment, so ``time[start:stop]`` is a segment.

    A new segment starts wherever two consecutive timestamps are MORE than ``max_gap`` days
    apart (a gap of exactly ``max_gap`` does not split). ``time`` must be strictly increasing.
    """
    if max_gap <= 0:
        raise ValueError("max_gap must be positive")
    time = np.asarray(time, dtype=float)
    if time.size == 0:
        return []
    step = np.diff(time)
    if not np.all(step > 0):
        raise ValueError("time must be finite and strictly increasing")
    breaks = np.where(step > max_gap)[0] + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [time.size]))
    return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]