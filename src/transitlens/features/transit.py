"""Transit-evidence features for one catalogue signal on one detrended star.

Pure NumPy. The light curve is folded on the catalogue ephemeris after a small LOCAL search
around it (period and epoch). The search is applied identically to every signal, so the
precision of the catalogue ephemeris cannot act as a hidden label. The same search is also
applied at "null" phases where no transit is expected, to measure how large a spurious
signal of the same kind typically is in this star's noise.

All times are BTJD (BJD - 2457000). Depths are relative flux (multiply by 1e6 for ppm).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BTJD_OFFSET = 2457000.0
SUN_LOGG = 4.438  # log10 of solar surface gravity in cgs
MIN_IN_TRANSIT_POINTS = 3

# Feature groups, used for ablation experiments in the paper.
EPHEMERIS_FEATURES = ["period_d", "duration_h", "duration_ratio"]
STELLAR_FEATURES = ["tmag", "teff", "logg", "rad"]
LIGHTCURVE_FEATURES = [
    "depth_ppm", "snr", "snr_null_z", "n_transits", "depth_chi2_red",
    "odd_even_sigma", "secondary_snr", "secondary_depth_ratio",
    "shape_ratio", "wing_ratio", "noise_ppm", "cdpp_dur_ppm",
]
SYSTEMATIC_FEATURES = ["crowdsap", "edge_median_in", "edge_frac_in", "n_sectors"]
ALL_FEATURES = EPHEMERIS_FEATURES + STELLAR_FEATURES + LIGHTCURVE_FEATURES + SYSTEMATIC_FEATURES
# Stored for inspection but NOT given to the models.
DIAGNOSTICS = ["usable", "reason", "period_shift_rel", "epoch_shift_over_dur", "n_in_transit",
               "n_points", "baseline_d"]


@dataclass(frozen=True)
class Ephemeris:
    period: float  # days
    epoch: float  # BTJD of one transit centre
    duration: float  # days, full transit duration


def to_btjd(epoch: float) -> float:
    """Catalogue epochs are BJD (about 2.46e6); light curves use BTJD. Accept either."""
    return epoch - BTJD_OFFSET if epoch > 2.4e6 else epoch


def phase_days(time: np.ndarray, period: float, epoch: float) -> np.ndarray:
    """Time from the nearest transit centre, in days, in [-period/2, period/2)."""
    return (time - epoch + 0.5 * period) % period - 0.5 * period


def _snr(flux: np.ndarray, mask: np.ndarray, base: float, sigma: float) -> float:
    n = int(mask.sum())
    if n < MIN_IN_TRANSIT_POINTS:
        return -np.inf
    return (base - float(flux[mask].mean())) / (sigma / np.sqrt(n))


def refine(
    time: np.ndarray, flux: np.ndarray, base: float, sigma: float, eph: Ephemeris,
    n_period: int = 9, n_epoch: int = 7,
) -> tuple[float, float, float]:
    """Best (period, epoch, box SNR) on a small grid around the catalogue ephemeris.

    The epoch is first moved to the transit nearest the middle of the data, so that a period
    change moves transits by the same amount at both ends. The grid spans +-duration/2 in
    epoch and +-duration/2 of drift at the ends of the data in period.
    """
    p0, dur = eph.period, eph.duration
    n_cycles = max((time[-1] - time[0]) / p0, 1.0)
    t_mid = 0.5 * (time[0] + time[-1])
    epoch_mid = eph.epoch + np.round((t_mid - eph.epoch) / p0) * p0
    d_period = dur / (4.0 * n_cycles)
    shifts = np.linspace(-0.5 * dur, 0.5 * dur, n_epoch)

    best = (p0, epoch_mid, -np.inf)
    for i in range(-(n_period // 2), n_period // 2 + 1):
        period = p0 + i * d_period
        phase = phase_days(time, period, epoch_mid)
        for shift in shifts:
            snr = _snr(flux, np.abs(phase - shift) < 0.5 * dur, base, sigma)
            if snr > best[2]:
                best = (period, epoch_mid + shift, snr)
    return best


def null_fractions(period: float, duration: float, count: int = 12) -> list[float]:
    """Phase offsets (fractions of the period) far from the primary and the secondary."""
    candidates = np.concatenate([np.arange(0.10, 0.41, 0.05), np.arange(0.60, 0.91, 0.05)])
    keep = [
        float(f) for f in candidates
        if min(f, 1 - f) * period > 2.5 * duration and abs(f - 0.5) * period > 2.5 * duration
    ]
    if len(keep) > count:
        keep = [keep[i] for i in np.unique(np.round(np.linspace(0, len(keep) - 1, count)).astype(int))]
    return keep


def expected_duration_ratio(duration_h: float, period: float, logg: float, rad: float) -> float:
    """Catalogue duration over the central-transit duration expected for a circular orbit
    around a star of this gravity and radius (13 h * (P/yr)^(1/3) * rho^(-1/3))."""
    if not (np.isfinite(logg) and np.isfinite(rad) and rad > 0 and period > 0):
        return float("nan")
    rho_rel = 10.0 ** (logg - SUN_LOGG) / rad  # stellar density in solar units
    expected_h = 13.0 * (period / 365.25) ** (1 / 3) * rho_rel ** (-1 / 3)
    return float(duration_h / expected_h)


def _box_depth(flux, mask, base, sigma):
    n = int(mask.sum())
    if n < MIN_IN_TRANSIT_POINTS:
        return float("nan"), float("nan"), n
    return base - float(flux[mask].mean()), sigma / np.sqrt(n), n


def _empty(reason: str) -> dict:
    row = {name: float("nan") for name in ALL_FEATURES + DIAGNOSTICS}
    row["usable"] = False
    row["reason"] = reason
    return row


def signal_features(
    time: np.ndarray, flux: np.ndarray, edge_distance: np.ndarray, sector: np.ndarray,
    eph: Ephemeris, *, crowdsap: float | None = None, stellar: dict | None = None,
) -> dict:
    """All features of one signal. ``usable`` is False (features NaN) if it cannot be measured."""
    stellar = stellar or {}
    row = _empty("")
    row.update(
        period_d=eph.period, duration_h=24.0 * eph.duration,
        tmag=stellar.get("tmag", np.nan), teff=stellar.get("teff", np.nan),
        logg=stellar.get("logg", np.nan), rad=stellar.get("rad", np.nan),
        crowdsap=np.nan if crowdsap is None else crowdsap,
        n_sectors=float(np.unique(sector).size) if len(sector) else 0.0,
        n_points=float(len(time)), baseline_d=float(time[-1] - time[0]) if len(time) else 0.0,
    )
    row["duration_ratio"] = expected_duration_ratio(
        24.0 * eph.duration, eph.period, row["logg"], row["rad"]
    )
    if len(time) < 100:
        return {**row, "usable": False, "reason": "too_few_points"}
    if not (eph.period > 0 and eph.duration > 0 and eph.duration < eph.period / 4):
        return {**row, "usable": False, "reason": "duration_not_below_quarter_period"}

    base = float(np.median(flux))
    sigma = 1.4826 * float(np.median(np.abs(flux - base)))
    cadence = float(np.median(np.diff(time)))
    if not (sigma > 0 and cadence > 0):
        return {**row, "usable": False, "reason": "zero_noise_or_cadence"}

    period, epoch, snr = refine(time, flux, base, sigma, eph)
    if not np.isfinite(snr):
        return {**row, "usable": False, "reason": "no_in_transit_data"}

    dur = eph.duration
    phase = phase_days(time, period, epoch)
    inside = np.abs(phase) < 0.5 * dur
    depth, _, n_in = _box_depth(flux, inside, base, sigma)

    # null distribution: the same local search at phases with no expected transit
    null_snr = []
    for fraction in null_fractions(eph.period, dur):
        shifted = Ephemeris(eph.period, eph.epoch + fraction * eph.period, dur)
        value = refine(time, flux, base, sigma, shifted)[2]
        if np.isfinite(value):
            null_snr.append(value)
    if len(null_snr) >= 4 and np.std(null_snr) > 0:
        snr_null_z = (snr - float(np.mean(null_snr))) / float(np.std(null_snr))
    else:
        snr_null_z = float("nan")

    # odd / even
    cycle = np.round((time - epoch) / period).astype(int)
    d_odd, e_odd, _ = _box_depth(flux, inside & (cycle % 2 == 1), base, sigma)
    d_even, e_even, _ = _box_depth(flux, inside & (cycle % 2 == 0), base, sigma)
    odd_even = abs(d_odd - d_even) / np.hypot(e_odd, e_even)

    # secondary eclipse at phase 0.5
    phase2 = phase_days(time, period, epoch + 0.5 * period)
    d_sec, e_sec, _ = _box_depth(flux, np.abs(phase2) < 0.5 * dur, base, sigma)
    secondary_snr = d_sec / e_sec if np.isfinite(d_sec) else float("nan")
    secondary_ratio = d_sec / depth if depth > 0 and np.isfinite(d_sec) else float("nan")

    # shape: centre against outer part of the nominal duration, and the wings just outside it
    d_centre, e_centre, _ = _box_depth(flux, np.abs(phase) < 0.25 * dur, base, sigma)
    outer = (np.abs(phase) >= 0.25 * dur) & (np.abs(phase) < 0.5 * dur)
    d_outer, _, _ = _box_depth(flux, outer, base, sigma)
    shape_ratio = d_outer / d_centre if np.isfinite(d_centre) and d_centre > 2 * e_centre else np.nan
    wings = (np.abs(phase) >= 0.5 * dur) & (np.abs(phase) < 0.75 * dur)
    d_wing, _, _ = _box_depth(flux, wings, base, sigma)
    wing_ratio = d_wing / depth if depth > 0 and np.isfinite(d_wing) else float("nan")

    # consistency between individual transits
    expected_points = max(dur / cadence, 1.0)
    n_transits, chi2_red = 0, float("nan")
    in_cycles = cycle[inside]
    if in_cycles.size:
        _, inverse = np.unique(in_cycles, return_inverse=True)
        counts = np.bincount(inverse)
        sums = np.bincount(inverse, weights=flux[inside])
        keep = counts >= max(MIN_IN_TRANSIT_POINTS, 0.5 * expected_points)
        n_transits = int(keep.sum())
        if n_transits >= 2:
            d_i = base - sums[keep] / counts[keep]
            e_i = sigma / np.sqrt(counts[keep])
            chi2_red = float(np.sum(((d_i - depth) / e_i) ** 2) / (n_transits - 1))

    edges = edge_distance[inside]
    row.update(
        usable=True, reason="",
        depth_ppm=1e6 * depth, snr=snr, snr_null_z=snr_null_z, n_transits=float(n_transits),
        depth_chi2_red=chi2_red, odd_even_sigma=float(odd_even),
        secondary_snr=float(secondary_snr), secondary_depth_ratio=float(secondary_ratio),
        shape_ratio=float(shape_ratio), wing_ratio=float(wing_ratio),
        noise_ppm=1e6 * sigma, cdpp_dur_ppm=1e6 * sigma / np.sqrt(expected_points),
        edge_median_in=float(np.median(edges)), edge_frac_in=float(np.mean(edges < 0.5)),
        period_shift_rel=(period - eph.period) / eph.period,
        epoch_shift_over_dur=((epoch - eph.epoch + 0.5 * eph.period) % eph.period
                              - 0.5 * eph.period) / dur,
        n_in_transit=float(n_in),
    )
    return row