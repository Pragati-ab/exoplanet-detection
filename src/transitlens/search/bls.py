"""Box Least Squares (BLS) transit search on a detrended light curve (requirement FR4).

Given only time and flux, find the period, epoch, duration and depth of the strongest
periodic dimming, and describe how trustworthy that peak is (alias structure, number of
transits). Pure NumPy, so it runs and is tested without any extra library.

Method (Kovacs, Zucker and Mazeh 2002), in plain words. For every trial period the light
curve is folded and cut into phase bins about 10 minutes wide. A box of trial duration is
slid around the phase, and at each position we ask: how much lower is the mean flux inside
the box than outside, in units of its uncertainty? The best (period, phase, duration) is the
one with the largest signal-to-noise ratio. Only DIPS count; brightenings are ignored.

Grids, and why they are what they are
  Periods    0.5 d up to half the data baseline (at least two transits), capped at 100 d.
             Uniform in P**(-1/3). A transit lasts about P**(1/3) (Kepler's third law), and
             the phase error that a period step makes grows with the number of cycles, so
             this spacing keeps the drift over the whole baseline at most 1/oversample of the
             shortest duration tried, at every period. (Same idea as Ofir 2014.)
  Durations  0.5, 0.75, 1, 1.5 and 2 times the duration of a central transit across a
             Sun-like star at that period (13 h x (P / 365 d)**(1/3)), kept between 0.5 h and
             P/4. This covers stars somewhat denser and less dense than the Sun.
Stars observed in sectors that are months or years apart (very common) would need hundreds
of thousands of trial periods if every sector were used at once. So the search is two-stage:
the coarse scan uses the largest block of data without a gap above 100 days, and each peak is
then refined on ALL the data, on a period grid fine enough for the full baseline. A period
found this way can sit on any one of the closely spaced aliases that long gaps create; the
refinement picks the one with the highest SNR, which is not guaranteed to be the true one.
Limitations: circular orbits only, one planet at a time, and stellar density is assumed solar
for the duration grid. The periodogram is a SNR, not a probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

BIN_DAYS = 10.0 / 1440.0  # width of the phase bins, and of the pre-binning of the data
MIN_PERIOD = 0.5  # days
MAX_PERIOD = 100.0  # days
OVERSAMPLE = 2.0  # phase drift over the baseline <= shortest duration / OVERSAMPLE
DURATION_FACTORS = np.array([0.5, 0.75, 1.0, 1.5, 2.0])
REF_DURATION_DAYS = 13.0 / 24.0  # central transit across the Sun at P = 365 d
MIN_DURATION_DAYS = 0.5 / 24.0
MAX_CLUSTER_GAP = 100.0  # days; data separated by more than this are searched in a second stage
MAX_FINE_STEPS = 4000  # cap on the fine period scan of one candidate over all the data
MIN_IN_BOX_POINTS = 5  # cadences inside the box, otherwise the position is ignored
ALIAS_RATIOS = (1 / 3, 1 / 2, 2 / 3, 3 / 2, 2.0, 3.0)
RELATIONS = {"same": 1.0, "half": 0.5, "double": 2.0, "third": 1 / 3, "triple": 3.0,
             "two_thirds": 2 / 3, "three_halves": 1.5}
ALIAS_TOLERANCE = 0.01  # relative; how close to ratio x P a grid period must be
DISTINCT_PEAK_SEPARATION = 0.02  # relative; peaks closer than this count as one


def reference_duration(period: np.ndarray | float) -> np.ndarray | float:
    """Duration in days of a central transit across a Sun-like star at ``period``."""
    return REF_DURATION_DAYS * (np.asarray(period) / 365.0) ** (1.0 / 3.0)


def period_grid(
    baseline: float, p_min: float = MIN_PERIOD, p_max: float | None = None,
    oversample: float = OVERSAMPLE,
) -> np.ndarray:
    """Trial periods, ascending, uniform in P**(-1/3). See the module docstring."""
    if baseline <= 0:
        raise ValueError("baseline must be positive")
    p_max = min(baseline / 2.0, MAX_PERIOD) if p_max is None else p_max
    if not 0 < p_min < p_max:
        raise ValueError(
            f"need 0 < p_min < p_max, got {p_min} and {p_max} (baseline {baseline:.1f} d)"
        )
    step = (float(DURATION_FACTORS.min()) * REF_DURATION_DAYS
            / (365.0 ** (1.0 / 3.0) * 3.0 * oversample * baseline))
    u = np.arange(p_max ** (-1.0 / 3.0), p_min ** (-1.0 / 3.0) + step, step)
    return np.sort(u ** -3.0)


def bin_light_curve(
    time: np.ndarray, flux: np.ndarray, width: float = BIN_DAYS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average into time bins: (mean time, mean flux, cadences per bin), empty bins dropped."""
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    index = np.floor((time - time[0]) / width).astype(np.int64)
    count = np.bincount(index)
    keep = count > 0
    t_mean = np.bincount(index, weights=time)[keep] / count[keep]
    f_mean = np.bincount(index, weights=flux)[keep] / count[keep]
    return t_mean, f_mean, count[keep].astype(float)


@dataclass(frozen=True)
class Candidate:
    period: float  # days
    epoch: float  # BTJD of the first transit centre inside the data
    duration_h: float
    depth_ppm: float
    snr: float  # BLS signal-to-noise of the box at this period
    n_transits: int  # transits with adequate data coverage
    sde: float  # how far the peak stands above the rest of the periodogram


@dataclass(frozen=True)
class BlsResult:
    periods: np.ndarray
    snr: np.ndarray  # best box SNR at each period
    duration_d: np.ndarray  # duration of that best box
    epoch: np.ndarray  # BTJD of the first transit centre
    depth: np.ndarray  # relative depth of that best box
    sde: float
    candidates: list[Candidate] = field(default_factory=list)  # distinct peaks, best first
    # SNR at simple ratios of the best period, relative to the best SNR
    aliases: dict[str, float] = field(default_factory=dict)
    sigma: float = float("nan")  # per-cadence scatter used
    baseline_d: float = float("nan")  # all the data
    search_baseline_d: float = float("nan")  # the block the coarse periodogram was computed on

    @property
    def best(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None


def count_transits(
    time: np.ndarray, period: float, epoch: float, duration: float, cadence: float | None = None
) -> int:
    """Transits that have at least 3 cadences and half of the expected ones inside the box."""
    if cadence is None:
        cadence = float(np.median(np.diff(time))) if len(time) > 1 else 2.0 / 1440.0
    cycle = np.round((time - epoch) / period)
    inside = np.abs(time - (epoch + cycle * period)) < 0.5 * duration
    if not inside.any():
        return 0
    _, counts = np.unique(cycle[inside], return_counts=True)
    return int((counts >= max(3.0, 0.5 * duration / cadence)).sum())


def _scan(t, y, precision, t_ref, periods):
    """Best box at every trial period. Returns arrays of snr, duration, epoch, depth."""
    n = len(periods)
    best_snr = np.full(n, -np.inf)
    best_dur = np.zeros(n)
    best_epoch = np.zeros(n)
    best_depth = np.zeros(n)
    w_total = precision.sum()
    ybar = float((precision * y).sum() / w_total)
    dev = precision * (y - ybar)
    for j, period in enumerate(periods):
        nb = int(np.ceil(period / BIN_DAYS))
        width = period / nb
        pb = np.minimum(((t - t_ref) % period / width).astype(np.int64), nb - 1)
        w = np.bincount(pb, weights=precision, minlength=nb)
        s = np.bincount(pb, weights=dev, minlength=nb)
        c = np.bincount(pb, minlength=nb).astype(float)
        durations = np.clip(
            DURATION_FACTORS * reference_duration(period), MIN_DURATION_DAYS, period / 4.0
        )
        ks = np.unique(np.maximum(np.round(durations / width).astype(int), 1))
        kmax = int(ks[-1])
        cw = np.concatenate(([0.0], np.cumsum(np.concatenate((w, w[:kmax])))))
        cs = np.concatenate(([0.0], np.cumsum(np.concatenate((s, s[:kmax])))))
        cc = np.concatenate(([0.0], np.cumsum(np.concatenate((c, c[:kmax])))))
        for k in ks:
            wb, sb, cb = cw[k:k + nb] - cw[:nb], cs[k:k + nb] - cs[:nb], cc[k:k + nb] - cc[:nb]
            wo = w_total - wb
            ok = (cb >= MIN_IN_BOX_POINTS) & (wb > 0) & (wo > 0)
            if not ok.any():
                continue
            snr = np.full(nb, -np.inf)
            snr[ok] = -sb[ok] / np.sqrt(wb[ok] * wo[ok] / w_total)
            i = int(np.argmax(snr))
            if snr[i] > best_snr[j]:
                best_snr[j] = snr[i]
                best_dur[j] = k * width
                best_epoch[j] = t_ref + (i + 0.5 * k) * width
                best_depth[j] = -sb[i] * w_total / (wb[i] * wo[i])
    return best_snr, best_dur, best_epoch, best_depth


def _refine(t, y, precision, period, epoch, duration, period_step):
    """Fine local search around a peak: period, epoch and duration on a denser grid.

    ``period_step`` (days) is the spacing of the nine trial periods, centred on ``period``.

    The coarse scan only tries five durations and bins the phase, so its duration can be off
    by tens of percent and its depth is diluted accordingly. Returns
    (period, epoch, duration, depth, snr) of the best fine box.
    """
    w_total = precision.sum()
    ybar = float((precision * y).sum() / w_total)
    dev = precision * (y - ybar)
    best = (-np.inf, period, epoch, duration, 0.0)
    for k in range(-4, 5):
        p = period + k * period_step
        for de in np.linspace(-0.5, 0.5, 9):
            e = epoch + de * duration
            phase = np.abs((t - e + 0.5 * p) % p - 0.5 * p)
            for df in np.geomspace(0.6, 1.6, 9):
                d = duration * df
                inside = phase < 0.5 * d
                wb = precision[inside].sum()
                wo = w_total - wb
                if inside.sum() < MIN_IN_BOX_POINTS or wb <= 0 or wo <= 0:
                    continue
                sb = dev[inside].sum()
                snr = -sb / np.sqrt(wb * wo / w_total)
                if snr > best[0]:
                    best = (snr, p, e, d, -sb * w_total / (wb * wo))
    snr, p, e, d, depth = best
    return p, e, d, depth, snr


def _smooth_background(x: np.ndarray, blocks: int = 40) -> np.ndarray:
    """Slowly varying level of ``x``: medians of consecutive blocks, joined by interpolation."""
    n = len(x)
    edges = np.linspace(0, n, min(blocks, max(n // 5, 1)) + 1).astype(int)
    centres = 0.5 * (edges[:-1] + edges[1:] - 1)
    medians = np.array([np.median(x[a:b]) for a, b in pairwise(edges)])
    return np.interp(np.arange(n), centres, medians)


def _fine_period(t, y, precision, t_ref, period, duration, search_baseline, baseline):
    """Re-scan a peak over ALL the data on a period grid fine enough for the full baseline.

    The coarse peak is only good to about its own width, d * P / search_baseline, so the scan
    covers two widths either side, in steps of a quarter of d * P / baseline.
    Returns (period, epoch, duration) of the best box.
    """
    half = 2.0 * duration * period / search_baseline
    step = 0.25 * duration * period / baseline
    count = int(min(np.ceil(2.0 * half / step), MAX_FINE_STEPS)) | 1
    periods = np.linspace(period - half, period + half, count)
    snr, dur, epoch, _ = _scan(t, y, precision, t_ref, periods)
    j = int(np.argmax(snr))
    return float(periods[j]), float(epoch[j]), float(dur[j])


def _clusters(time: np.ndarray, max_gap: float) -> list[tuple[int, int]]:
    breaks = np.where(np.diff(time) > max_gap)[0] + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [len(time)]))
    return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def match_period(
    candidates: list[Candidate], target: float, tolerance: float = 0.01
) -> tuple[int, str] | None:
    """(rank, relation) of the best-ranked candidate whose period is ``target`` or a simple
    multiple or fraction of it (relation "same", "half", "double", ...); None if none is."""
    for rank, c in enumerate(candidates):
        for name, ratio in RELATIONS.items():
            if abs(c.period / (ratio * target) - 1.0) < tolerance:
                return rank, name
    return None


def alias_structure(periods: np.ndarray, snr: np.ndarray, best_period: float) -> dict[str, float]:
    """SNR at simple ratios of the best period, divided by the best SNR (NaN outside the grid)."""
    peak = float(snr[np.argmin(np.abs(periods - best_period))])
    out = {}
    names = {1 / 3: "1/3", 1 / 2: "1/2", 2 / 3: "2/3", 3 / 2: "3/2", 2.0: "2", 3.0: "3"}
    for ratio in ALIAS_RATIOS:
        target = ratio * best_period
        near = np.abs(periods / target - 1.0) < ALIAS_TOLERANCE
        found = near.any() and peak > 0
        out[names[ratio]] = float(snr[near].max() / peak) if found else float("nan")
    return out


def bls_search(
    time: np.ndarray, flux: np.ndarray, *, p_min: float = MIN_PERIOD, p_max: float | None = None,
    oversample: float = OVERSAMPLE, n_candidates: int = 5,
) -> BlsResult:
    """Search a detrended light curve (flux about 1, time in BTJD, strictly increasing)."""
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if time.shape != flux.shape or time.ndim != 1:
        raise ValueError("time and flux must be 1-D arrays of the same length")
    if len(time) < 200:
        raise ValueError("too few cadences for a transit search (need at least 200)")
    if not (np.all(np.isfinite(time)) and np.all(np.isfinite(flux))):
        raise ValueError("time and flux must be finite")
    if not np.all(np.diff(time) > 0):
        raise ValueError("time must be strictly increasing")

    baseline = float(time[-1] - time[0])
    start, stop = max(_clusters(time, MAX_CLUSTER_GAP), key=lambda c: c[1] - c[0])
    t_search, f_search = time[start:stop], flux[start:stop]
    if len(t_search) < 200:
        raise ValueError("the largest block of data has too few cadences for a transit search")
    search_baseline = float(t_search[-1] - t_search[0])
    sigma = 1.4826 * float(np.median(np.abs(f_search - np.median(f_search))))
    if not sigma > 0:
        raise ValueError("flux has no scatter")
    periods = period_grid(search_baseline, p_min, p_max, oversample)
    t, y, n = bin_light_curve(t_search, f_search)
    snr, duration, epoch, depth = _scan(t, y, n / sigma**2, t_search[0], periods)

    finite = np.isfinite(snr)
    trend = np.full(len(snr), np.nan)
    trend[finite] = _smooth_background(snr[finite])
    resid = (snr - trend)[finite]
    sde = float((resid.max() - resid.mean()) / resid.std()) if resid.std() > 0 else float("nan")

    wide = baseline > 1.5 * search_baseline
    if wide:
        t_all, y_all, n_all = bin_light_curve(time, flux)
    candidates: list[Candidate] = []  # refined, then sorted by SNR
    cadence = float(np.median(np.diff(time)))
    for j in np.argsort(np.where(finite, snr, -np.inf))[::-1][:2000]:
        if not finite[j] or len(candidates) >= n_candidates:
            break
        if any(abs(periods[j] / c.period - 1.0) < DISTINCT_PEAK_SEPARATION for c in candidates):
            continue
        p, e, d = float(periods[j]), float(epoch[j]), float(duration[j])
        if wide:
            p, e, d = _fine_period(t_all, y_all, n_all / sigma**2, time[0], p, d,
                                   search_baseline, baseline)
            step = 0.25 * d * p / baseline
            p, e, d, dep, fine_snr = _refine(t_all, y_all, n_all / sigma**2, p, e, d, step)
        else:
            step = 0.25 * d * p / search_baseline
            p, e, d, dep, fine_snr = _refine(t, y, n / sigma**2, p, e, d, step)
        transits = count_transits(time, p, e, d, cadence)
        if transits < 2:
            continue
        candidates.append(Candidate(
            period=float(p), epoch=float(e), duration_h=float(24 * d),
            depth_ppm=float(1e6 * dep), snr=float(fine_snr), n_transits=transits, sde=sde,
        ))
    candidates.sort(key=lambda c: -c.snr)
    aliases = {}
    if candidates:
        aliases = alias_structure(periods, np.where(finite, snr, -np.inf), candidates[0].period)
    return BlsResult(periods, snr, duration, epoch, depth, sde, candidates, aliases, sigma,
                     baseline, search_baseline)
