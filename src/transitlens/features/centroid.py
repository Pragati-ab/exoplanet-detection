"""Centroid-shift features: does the apparent position of the light move during transit?

If the dimming comes from a different star than the target (a background or blended
eclipsing binary), the flux-weighted centroid of the aperture moves when the dimming
happens: the light that disappears is off-centre. A planet transiting the target barely
moves it. The SPOC light-curve files already hold the centroid (MOM_CENTR1 = column,
MOM_CENTR2 = row, in pixels), so no new download is needed.

Method, per sector segment: subtract a 1-day running median from each axis (removes pointing
drift), then compare the in-transit residuals with the scatter of the out-of-transit ones.
Pure NumPy. Limits: single-pixel scale (TESS: about 21 arcsec per pixel); the offset in arcsec
assumes the dimming source is the only thing that moves the centroid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from transitlens.features.transit import MIN_IN_TRANSIT_POINTS, phase_days, to_btjd
from transitlens.preprocess.cadences import QUALITY_BITMASK
from transitlens.preprocess.detrend import DEFAULT_MIN_POINTS, DEFAULT_WINDOW_DAYS, running_median
from transitlens.preprocess.segments import DEFAULT_MAX_GAP_DAYS, find_segments

ARCSEC_PER_PIXEL = 21.0
CENTROID_FEATURES = ["centroid_shift_pix", "centroid_shift_sigma", "centroid_offset_arcsec"]
CENTROID_DIAGNOSTICS = ["n_in_centroid"]


def select_centroids(
    time: np.ndarray, column: np.ndarray, row: np.ndarray, quality: np.ndarray,
    bitmask: int = QUALITY_BITMASK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Usable centroid cadences of one sector: finite time and centroid, no masked quality bit.

    Returns native-byte-order float64 copies (safe after the FITS file is closed), in strictly
    increasing time order.
    """
    time = np.array(time, dtype=np.float64, copy=True)
    column = np.array(column, dtype=np.float64, copy=True)
    row = np.array(row, dtype=np.float64, copy=True)
    quality = np.array(quality, dtype=np.int64, copy=True)
    if not len(time) == len(column) == len(row) == len(quality):
        raise ValueError("time, column, row and quality must have the same length")
    keep = np.isfinite(time) & np.isfinite(column) & np.isfinite(row) & ((quality & bitmask) == 0)
    time, column, row = time[keep], column[keep], row[keep]
    order = np.argsort(time, kind="stable")
    time, column, row = time[order], column[order], row[order]
    first = np.concatenate(([True], np.diff(time) > 0)) if time.size else np.array([], dtype=bool)
    return time[first], column[first], row[first]


def star_residuals(
    sectors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drift-free residuals of every sector of one star, joined in time order.

    Each sector is detrended on its own, so a pointing change between sectors never leaks
    into the running median.
    """
    parts = [centroid_residuals(t, c, r) for t, c, r in sectors if len(t)]
    parts = [p for p in parts if len(p[0])]
    if not parts:
        empty = np.array([])
        return empty, empty, empty
    parts.sort(key=lambda p: p[0][0])
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))  # type: ignore[return-value]


def centroid_residuals(
    time: np.ndarray, column: np.ndarray, row: np.ndarray,
    window: float = DEFAULT_WINDOW_DAYS, max_gap: float = DEFAULT_MAX_GAP_DAYS,
    min_points: int = DEFAULT_MIN_POINTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time, column residual, row residual) of the cadences kept, drift removed per segment.

    ``time`` must be finite and strictly increasing, centroids finite (select them first).
    """
    times, dcols, drows = [], [], []
    for start, stop in find_segments(time, max_gap):
        if stop - start < min_points:
            continue
        t = time[start:stop]
        times.append(t)
        dcols.append(column[start:stop] - running_median(t, column[start:stop], window))
        drows.append(row[start:stop] - running_median(t, row[start:stop], window))
    if not times:
        empty = np.array([])
        return empty, empty, empty
    return np.concatenate(times), np.concatenate(dcols), np.concatenate(drows)


def _nan_row() -> dict:
    row = {name: float("nan") for name in CENTROID_FEATURES}
    row["n_in_centroid"] = 0.0
    return row


def centroid_signal_features(
    time: np.ndarray, dcol: np.ndarray, drow: np.ndarray,
    period: float, epoch: float, duration: float, depth_ppm: float,
) -> dict:
    """Features of one signal from drift-free centroid residuals (see ``centroid_residuals``).

    centroid_shift_pix      length of the mean in-transit centroid displacement (pixels)
    centroid_shift_sigma    its significance: sqrt of the summed squared per-axis z-scores
    centroid_offset_arcsec  displacement / depth x pixel scale: how far from the target the
                            dimming source would sit if it caused all of the shift
    """
    if len(time) < 100 or not (period > 0 and duration > 0):
        return _nan_row()
    phase = phase_days(time, period, epoch)
    inside = np.abs(phase) < 0.5 * duration
    outside = np.abs(phase) > duration
    n_in = int(inside.sum())
    if n_in < MIN_IN_TRANSIT_POINTS or outside.sum() < 50:
        return {**_nan_row(), "n_in_centroid": float(n_in)}

    def robust_sigma(x: np.ndarray) -> float:
        return 1.4826 * float(np.median(np.abs(x - np.median(x))))

    sigma_c, sigma_r = robust_sigma(dcol[outside]), robust_sigma(drow[outside])
    if not (sigma_c > 0 and sigma_r > 0):
        return {**_nan_row(), "n_in_centroid": float(n_in)}
    # in-transit mean against the out-of-transit median (about 0 after detrending)
    shift_c = float(dcol[inside].mean() - np.median(dcol[outside]))
    shift_r = float(drow[inside].mean() - np.median(drow[outside]))
    z_c = shift_c / (sigma_c / np.sqrt(n_in))
    z_r = shift_r / (sigma_r / np.sqrt(n_in))
    shift = float(np.hypot(shift_c, shift_r))
    depth = depth_ppm * 1e-6
    offset = ARCSEC_PER_PIXEL * shift / depth if np.isfinite(depth) and depth > 1e-5 else np.nan
    return {
        "centroid_shift_pix": shift,
        "centroid_shift_sigma": float(np.hypot(z_c, z_r)),
        "centroid_offset_arcsec": float(min(offset, 1e4)) if np.isfinite(offset) else np.nan,
        "n_in_centroid": float(n_in),
    }


def refined_ephemeris(
    period: float, epoch: float, duration: float, period_shift_rel: float, epoch_shift_over_dur: float
) -> tuple[float, float]:
    """The (period, epoch in BTJD) the transit features were measured at.

    ``features.csv`` stores the local-search result as a relative period shift and an epoch
    shift in units of the duration; this undoes that so the centroid uses the same ephemeris.
    A missing shift (NaN) means the catalogue values.
    """
    dp = 0.0 if not np.isfinite(period_shift_rel) else period_shift_rel
    de = 0.0 if not np.isfinite(epoch_shift_over_dur) else epoch_shift_over_dur
    return period * (1.0 + dp), to_btjd(epoch) + de * duration


def star_centroid_rows(
    residuals: tuple[np.ndarray, np.ndarray, np.ndarray], signals: pd.DataFrame
) -> list[dict]:
    """Centroid features for every row of ``signals`` (all of one star).

    ``signals`` needs: toi, tid, pl_orbper, pl_tranmid, pl_trandurh, depth_ppm,
    period_shift_rel, epoch_shift_over_dur.
    """
    time, dcol, drow = residuals
    rows = []
    for s in signals.itertuples(index=False):
        duration = float(s.pl_trandurh) / 24.0
        period, epoch = refined_ephemeris(
            float(s.pl_orbper), float(s.pl_tranmid), duration,
            float(s.period_shift_rel), float(s.epoch_shift_over_dur),
        )
        features = centroid_signal_features(time, dcol, drow, period, epoch, duration, float(s.depth_ppm))
        rows.append({"toi": s.toi, "tid": s.tid, **features})
    return rows


def merge_features(features: pd.DataFrame, centroid: pd.DataFrame) -> pd.DataFrame:
    """Join centroid columns onto the feature table by (toi, tid). Unmatched rows get NaN."""
    columns = ["toi", "tid", *CENTROID_FEATURES, *CENTROID_DIAGNOSTICS]
    extra = centroid[columns].drop_duplicates(["toi", "tid"])
    return features.drop(columns=[c for c in columns[2:] if c in features], errors="ignore").merge(
        extra, on=["toi", "tid"], how="left", validate="one_to_one"
    )