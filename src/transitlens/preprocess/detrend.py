"""Time-based running-median detrending, applied segment by segment.

The trend at each cadence is the median of all flux values within +-window/2 days of it.
A median ignores a minority of low points, so as long as a transit fills well under half
of the window, the trend follows the slow variations but not the transit. Dividing the flux
by the trend then leaves a flat light curve with the transits still in it.

The window must be well above the transit duration. Measured on a synthetic light curve
(2.05 h box transit, 1 % deep, period 0.94 d, tests/test_detrend.py), the fraction of the
injected depth that survives is about: 99 % for a 24 h window, 94 % for 3 x the duration,
48 % for 2 x, 10 % for 1.5 x and 3 % for 0.5 x. So a window of ~3 x the longest transit
duration searched for costs several percent of the depth, and shorter windows lose it fast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from transitlens.preprocess.normalise import NormalisedSector
from transitlens.preprocess.segments import DEFAULT_MAX_GAP_DAYS, find_segments

DEFAULT_WINDOW_DAYS = 1.0  # >= 3 x transit durations up to ~8 hours
DEFAULT_MIN_POINTS = 50  # segments with fewer cadences are dropped (about 100 minutes)


def running_median(time: np.ndarray, flux: np.ndarray, window: float) -> np.ndarray:
    """Median of ``flux`` over all points with ``|time - t_i| <= window / 2``, for every i.

    The window is measured in days, not in number of points, so missing cadences do not
    stretch it. Near the ends of the data the window is truncated (fewer points are used).
    ``time`` must be strictly increasing and ``flux`` finite.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if time.ndim != 1 or time.shape != flux.shape:
        raise ValueError("time and flux must be 1-D arrays of the same length")
    if time.size == 0:
        return np.array([])
    if not np.all(np.diff(time) > 0):
        raise ValueError("time must be finite and strictly increasing")
    if not np.all(np.isfinite(flux)):
        raise ValueError("flux must be finite")

    half = window / 2.0
    left = np.searchsorted(time, time - half, side="left")
    right = np.searchsorted(time, time + half, side="right")
    trend = np.empty_like(flux)
    for i in range(time.size):
        trend[i] = np.median(flux[left[i]:right[i]])
    return trend


@dataclass(frozen=True)
class DetrendedSector:
    tic_id: int
    sector: int
    time: np.ndarray  # BTJD, only the cadences that were kept
    flux: np.ndarray  # normalised flux divided by the trend (about 1)
    flux_err: np.ndarray  # normalised error divided by the trend
    trend: np.ndarray  # the running median that was divided out
    edge_distance: np.ndarray  # days from each cadence to the nearest end of its segment
    scale: float  # sector median flux in e-/s from normalisation
    window: float  # days
    max_gap: float  # days
    segments: tuple[tuple[int, int], ...]  # (start, stop) index ranges in the arrays above
    n_dropped: int  # cadences removed because their segment was shorter than min_points
    n_clipped: int = 0  # cadences removed by upward clipping (see clip.py)

    def __len__(self) -> int:
        return len(self.time)


def _join(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if parts else np.array([])


def detrend_sector(
    sector_lc: NormalisedSector,
    window: float = DEFAULT_WINDOW_DAYS,
    max_gap: float = DEFAULT_MAX_GAP_DAYS,
    min_points: int = DEFAULT_MIN_POINTS,
) -> DetrendedSector:
    """Split at long gaps, take the running median of each segment, divide it out."""
    times, fluxes, errors, trends, edge_distances = [], [], [], [], []
    bounds: list[tuple[int, int]] = []
    n_dropped = 0
    position = 0

    for start, stop in find_segments(sector_lc.time, max_gap):
        n = stop - start
        if n < min_points:
            n_dropped += n
            continue
        t = sector_lc.time[start:stop]
        f = sector_lc.flux[start:stop]
        e = sector_lc.flux_err[start:stop]
        trend = running_median(t, f, window)
        if not np.all(trend > 0):
            raise ValueError(f"non-positive trend in sector {sector_lc.sector}")
        times.append(t)
        fluxes.append(f / trend)
        errors.append(e / trend)
        trends.append(trend)
        # The truncated window near a segment end is off-centre, which adds scatter
        # (about 220 ppm vs 130 ppm in the interior for the test star), so keep the distance.
        edge_distances.append(np.minimum(t - t[0], t[-1] - t))
        bounds.append((position, position + n))
        position += n

    return DetrendedSector(
        tic_id=sector_lc.tic_id,
        sector=sector_lc.sector,
        time=_join(times),
        flux=_join(fluxes),
        flux_err=_join(errors),
        trend=_join(trends),
        edge_distance=_join(edge_distances),
        scale=sector_lc.scale,
        window=window,
        max_gap=max_gap,
        segments=tuple(bounds),
        n_dropped=n_dropped,
    )