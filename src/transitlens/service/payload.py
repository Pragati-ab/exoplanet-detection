"""The arrays a chart needs: the binned light curve and the folded transit of each signal.

Plain numpy in, JSON-safe lists out. Everything is binned or thinned so that a report stays
around a hundred kilobytes however many cadences the star has.
"""
from __future__ import annotations

import math

import numpy as np

STAGES = ("download", "clean", "stellar", "search", "score")


def _num(value, digits: int):
    """A float rounded for JSON, None for NaN or infinity."""
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _bin_mean(index: np.ndarray, values: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(index, minlength=n_bins)
    sums = np.bincount(index, weights=values, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan), counts


def light_curve_payload(time, flux, sector, bin_minutes: float = 30.0,
                        max_points: int = 2500) -> dict:
    """Per-sector flux in ppm, averaged in ``bin_minutes`` bins (coarser if over ``max_points``)."""
    time, flux, sector = (np.asarray(a) for a in (time, flux, sector))
    keep = np.isfinite(time) & np.isfinite(flux)
    time, flux, sector = time[keep], flux[keep], sector[keep]
    out = []
    for number in np.unique(sector):
        mask = sector == number
        t, f = time[mask], (flux[mask] - 1.0) * 1e6
        width = bin_minutes / 1440.0
        while True:
            index = np.floor((t - t[0]) / width).astype(int)
            n_bins = int(index.max()) + 1
            mean_f, counts = _bin_mean(index, f, n_bins)
            mean_t, _ = _bin_mean(index, t, n_bins)
            ok = counts >= 2
            if ok.sum() <= max_points:
                break
            width *= 2
        out.append({"sector": int(number), "t": [round(float(v), 4) for v in mean_t[ok]],
                    "f": [round(float(v), 1) for v in mean_f[ok]]})
    return {"bin_minutes": round(width * 1440.0, 1) if out else bin_minutes, "sectors": out}


def fold_payload(time, flux, period: float, epoch: float, duration_d: float, *,
                 n_near: int = 1500, n_far: int = 1200) -> dict | None:
    """The light curve folded on one signal, as points the chart can bin and draw.

    ``d`` is the time from mid-transit in days (-P/2 to P/2), ``y`` the flux in ppm and ``odd`` is
    1 for odd transits. Points within three durations of mid-transit (the zoomed view) and the
    rest of the orbit (the full-phase view) are thinned separately so both views stay populated.
    ``scatter_ppm`` is the robust scatter of the out-of-transit cadences."""
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    keep = np.isfinite(time) & np.isfinite(flux)
    if not (keep.any() and math.isfinite(period) and period > 0 and math.isfinite(epoch)):
        return None
    time, ppm = time[keep], (flux[keep] - 1.0) * 1e6
    dt = (time - epoch + period / 2.0) % period - period / 2.0
    cycle = np.round((time - epoch) / period).astype(int)
    duration_d = max(duration_d, 0.0) if math.isfinite(duration_d) else 0.0
    half = min(max(3.0 * duration_d, 0.05), period / 2.0)
    near = np.abs(dt) <= half
    outside = ppm[np.abs(dt) > 0.75 * duration_d]
    scatter = (1.4826 * float(np.median(np.abs(outside - np.median(outside))))
               if outside.size else float("nan"))

    rng = np.random.default_rng(0)

    def thin(index: np.ndarray, limit: int) -> np.ndarray:
        return np.sort(rng.choice(index, limit, replace=False)) if index.size > limit else index

    chosen = np.concatenate([thin(np.flatnonzero(near), n_near),
                             thin(np.flatnonzero(~near), n_far)])
    chosen.sort()
    return {
        "half_window_h": _num(half * 24.0, 3), "scatter_ppm": _num(scatter, 1),
        "points": {"d": [round(float(v), 5) for v in dt[chosen]],
                   "y": [round(float(v), 1) for v in ppm[chosen]],
                   "odd": [int(v) for v in cycle[chosen] % 2]},
    }


def attach_payloads(report: dict, time, flux, sector) -> dict:
    """Add the light curve and each signal's fold to a report dict (in place, and returned)."""
    report["lightcurve"] = light_curve_payload(time, flux, sector)
    nan = float("nan")
    for candidate in report.get("candidates", []):
        period, epoch, hours = (nan if candidate.get(k) is None else candidate[k]
                                for k in ("period_d", "epoch_btjd", "duration_h"))
        candidate["fold"] = fold_payload(time, flux, period, epoch, hours / 24.0)
    return report
