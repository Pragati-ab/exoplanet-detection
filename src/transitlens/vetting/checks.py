"""Vetting diagnostics (requirement FR5): checks a researcher can read, not just a score.

Each check returns a value, an uncertainty (None where it cannot be estimated, and the reason
says so), the threshold used, a status (pass / fail / inconclusive / not_run) and a reason in
plain language. A "fail" means the signal behaves like a false positive in this respect; it is
a warning to look closer, not a verdict, and "pass" does not prove a planet.

THRESHOLDS ARE PROVISIONAL. The conventional ones (7.1 sigma detection, 3 sigma odd/even) come
from the Kepler/TESS vetting literature; the rest were set by reasoning about the physics and
are checked against the labelled development signals by scripts/calibrate_vetting.py, which
reports how many known planets each check would wrongly fail. Uncertainties of the SNR-type
checks are 1 sigma by construction and assume white noise, so they are optimistic.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from transitlens.search.bls import RELATIONS

PASS, FAIL, INCONCLUSIVE, NOT_RUN = "pass", "fail", "inconclusive", "not_run"


@dataclass(frozen=True)
class Thresholds:
    snr_pass: float = 7.1  # detection threshold used by Kepler and TESS pipelines
    snr_fail: float = 5.0
    transits_pass: int = 3  # two transits is the minimum, three allow a consistency check
    odd_even_fail: float = 3.0  # sigma
    odd_even_ok: float = 2.0
    odd_even_frac_fail: float = 0.3  # ...and the depths must differ by this fraction of the depth
    secondary_snr_fail: float = 7.1
    secondary_snr_watch: float = 4.0
    secondary_ratio_fail: float = 0.5  # secondary depth / primary depth: comparable = binary-like
    shape_pass: float = 0.75  # outer / central depth: about 1 for a flat bottom, about 0.5 for a V
    shape_fail: float = 0.55
    duration_low: float = 0.3  # observed / expected duration for a central transit
    duration_high: float = 1.3
    duration_fail_low: float = 0.1
    duration_fail_high: float = 2.0
    edge_fail: float = 0.5  # fraction of in-transit cadences near the ends of data segments
    edge_watch: float = 0.25
    alias_half_fail: float = 1.0  # BLS SNR at P/2 relative to P; a clean signal gives about 0.7
    alias_half_watch: float = 0.9
    dump_fail: float = 0.5  # fraction of transits that coincide with a momentum dump
    dump_watch: float = 0.25
    crossmatch_tolerance: float = 0.01


DEFAULT = Thresholds()


@dataclass(frozen=True)
class Check:
    name: str
    value: float | None
    uncertainty: float | None
    threshold: str
    status: str
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _num(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _unmeasured(name: str, threshold: str, what: str) -> Check:
    return Check(name, None, None, threshold, INCONCLUSIVE, f"{what} could not be measured.")


def signal_strength(snr, t: Thresholds = DEFAULT) -> Check:
    name, rule = "signal_strength", f"pass if SNR >= {t.snr_pass}, fail if < {t.snr_fail}"
    v = _num(snr)
    if v is None:
        return _unmeasured(name, rule, "The signal-to-noise ratio")
    if v >= t.snr_pass:
        return Check(name, v, 1.0, rule, PASS,
                     f"Detected at {v:.1f} sigma, above the usual {t.snr_pass} sigma threshold.")
    if v < t.snr_fail:
        return Check(name, v, 1.0, rule, FAIL, f"Only {v:.1f} sigma: indistinguishable from noise.")
    return Check(name, v, 1.0, rule, INCONCLUSIVE, f"{v:.1f} sigma is marginal.")


def transit_coverage(n_transits, t: Thresholds = DEFAULT) -> Check:
    name, rule = "transit_count", f"pass if >= {t.transits_pass} transits with data, fail if < 2"
    v = _num(n_transits)
    if v is None:
        return _unmeasured(name, rule, "The number of transits")
    n = int(v)
    if n >= t.transits_pass:
        return Check(name, v, 0.0, rule, PASS, f"{n} transits have adequate data.")
    if n >= 2:
        return Check(name, v, 0.0, rule, INCONCLUSIVE,
                     f"Only {n} transits: consistency between events cannot be checked well.")
    return Check(name, v, 0.0, rule, FAIL, "Fewer than two transits have adequate data.")


def odd_even(sigma, snr=None, t: Thresholds = DEFAULT) -> Check:
    """Odd and even transits must differ both significantly and by a sizeable fraction of the
    depth. Significance alone over-fails bright, high-SNR planets whose tiny white-noise error
    makes any small systematic look huge. The fractional difference is estimated from the sigma
    and the signal SNR (about 2 * sigma / SNR); without an SNR the significance alone decides."""
    name = "odd_even_depth"
    rule = (f"fail if odd and even transits differ by >= {t.odd_even_fail} sigma and by >= "
            f"{100 * t.odd_even_frac_fail:.0f}% of the depth")
    v, s = _num(sigma), _num(snr)
    if v is None:
        return _unmeasured(name, rule, "The odd/even depth difference")
    frac = 2.0 * v / s if s is not None and s > 0 else None
    size = "" if frac is None else f" (about {100 * frac:.0f}% of the depth)"
    if v >= t.odd_even_fail:
        if frac is None or frac >= t.odd_even_frac_fail:
            return Check(name, v, 1.0, rule, FAIL,
                         f"Odd and even transits differ by {v:.1f} sigma{size}: possibly an "
                         "eclipsing binary at twice this period.")
        return Check(name, v, 1.0, rule, INCONCLUSIVE,
                     f"Odd and even depths differ by {v:.1f} sigma but only slightly{size}.")
    if v >= t.odd_even_ok:
        return Check(name, v, 1.0, rule, INCONCLUSIVE,
                     f"Odd and even depths differ by {v:.1f} sigma{size}.")
    return Check(name, v, 1.0, rule, PASS, f"Odd and even transits agree ({v:.1f} sigma apart).")


def secondary_eclipse(snr, ratio, t: Thresholds = DEFAULT) -> Check:
    name = "secondary_eclipse"
    rule = (f"fail if a dip at phase 0.5 has SNR >= {t.secondary_snr_fail} and depth >= "
            f"{t.secondary_ratio_fail} of the primary")
    s, r = _num(snr), _num(ratio)
    if s is None:
        return _unmeasured(name, rule, "The signal at phase 0.5")
    if s >= t.secondary_snr_fail and r is not None and r >= t.secondary_ratio_fail:
        return Check(name, s, 1.0, rule, FAIL,
                     f"A dip of {100 * r:.0f}% of the primary depth ({s:.1f} sigma) sits at phase "
                     "0.5: an eclipsing binary, or this period is half of the true one.")
    if s >= t.secondary_snr_watch:
        return Check(name, s, 1.0, rule, INCONCLUSIVE,
                     f"There is a {s:.1f} sigma dip at phase 0.5, too shallow to call it a binary.")
    return Check(name, s, 1.0, rule, PASS, "No significant dip at phase 0.5.")


def transit_shape(ratio, t: Thresholds = DEFAULT) -> Check:
    name = "transit_shape"
    rule = (f"pass if outer/central depth >= {t.shape_pass} (U-shaped), "
            f"fail if < {t.shape_fail} (V-shaped)")
    v = _num(ratio)
    if v is None:
        return _unmeasured(name, rule, "The transit shape")
    note = "Uncertainty not estimated."
    if v >= t.shape_pass:
        return Check(name, v, None, rule, PASS, f"Flat-bottomed (U-shaped), ratio {v:.2f}. {note}")
    if v < t.shape_fail:
        return Check(name, v, None, rule, FAIL,
                     f"V-shaped (ratio {v:.2f}), typical of a grazing or blended binary. {note}")
    return Check(name, v, None, rule, INCONCLUSIVE,
                 f"Between U- and V-shaped (ratio {v:.2f}). {note}")


def duration_plausibility(ratio, t: Thresholds = DEFAULT) -> Check:
    name = "duration_plausibility"
    rule = (f"pass if observed/expected duration is {t.duration_low} to {t.duration_high}; "
            f"fail if above {t.duration_fail_high} or below {t.duration_fail_low}")
    v = _num(ratio)
    if v is None:
        return _unmeasured(name, rule, "The expected duration (stellar parameters may be missing)")
    note = "Stellar-parameter uncertainty is not included."
    if t.duration_low <= v <= t.duration_high:
        return Check(name, v, None, rule, PASS,
                     f"The transit lasts {v:.2f} times what a planet around this star "
                     f"would give. {note}")
    if v > t.duration_fail_high or v < t.duration_fail_low:
        side = "too long" if v > 1 else "too short"
        return Check(name, v, None, rule, FAIL,
                     f"The transit is {side} for a planet around this star ({v:.2f} times the "
                     f"expectation): the dimming may come from another star. {note}")
    return Check(name, v, None, rule, INCONCLUSIVE,
                 f"Duration is {v:.2f} times the expectation. {note}")


def systematics_edges(edge_fraction, t: Thresholds = DEFAULT) -> Check:
    name = "edge_systematics"
    rule = f"fail if >= {t.edge_fail} of in-transit cadences are within 0.5 d of a data gap"
    v = _num(edge_fraction)
    if v is None:
        return _unmeasured(name, rule, "The edge fraction")
    if v >= t.edge_fail:
        return Check(name, v, None, rule, FAIL,
                     f"{100 * v:.0f}% of in-transit data lie next to data gaps, where instrumental "
                     "ramps are common.")
    if v >= t.edge_watch:
        return Check(name, v, None, rule, INCONCLUSIVE,
                     f"{100 * v:.0f}% of in-transit data lie near gaps.")
    return Check(name, v, None, rule, PASS, "In-transit data are away from data gaps.")


def momentum_dumps(
    epoch, period, duration_d, time_range, dump_times, t: Thresholds = DEFAULT,
    observed_time=None,
) -> Check:
    """Do the transits line up with spacecraft momentum dumps (a known source of fake dips)?

    ``observed_time`` (the cadence times of the light curve), if given, restricts the count to
    transits that have data; transits that fall in gaps are ignored."""
    name = "momentum_dump_overlap"
    rule = f"fail if >= {t.dump_fail} of transits fall within one duration of a momentum dump"
    if dump_times is None:
        return Check(name, None, None, rule, NOT_RUN, "Momentum-dump times were not available.")
    start, stop = time_range
    first = math.ceil((start - epoch) / period)
    centres = epoch + period * np.arange(first, math.floor((stop - epoch) / period) + 1)
    if observed_time is not None and len(centres):
        times = np.asarray(observed_time, dtype=float)
        index = np.clip(np.searchsorted(times, centres), 1, len(times) - 1)
        gap = np.minimum(np.abs(times[index] - centres), np.abs(times[index - 1] - centres))
        centres = centres[gap < 0.5 * duration_d]
    if len(centres) == 0:
        return _unmeasured(name, rule, "Transit times")
    dumps = np.asarray(dump_times, dtype=float)
    if dumps.size == 0:
        return Check(name, 0.0, None, rule, PASS, "No momentum dumps in the data.")
    nearest = np.min(np.abs(centres[:, None] - dumps[None, :]), axis=1)
    fraction = float(np.mean(nearest < duration_d))
    if fraction >= t.dump_fail:
        return Check(name, fraction, None, rule, FAIL,
                     f"{100 * fraction:.0f}% of transits coincide with momentum dumps.")
    if fraction >= t.dump_watch:
        return Check(name, fraction, None, rule, INCONCLUSIVE,
                     f"{100 * fraction:.0f}% of transits coincide with momentum dumps.")
    return Check(name, fraction, None, rule, PASS, "Transits do not line up with momentum dumps.")


def period_alias(alias_half, possible_alias_of, alias_ratio, t: Thresholds = DEFAULT) -> Check:
    name = "period_alias"
    rule = (f"fail if this is a multiple/fraction of a stronger peak, or if the signal at P/2 is "
            f">= {t.alias_half_fail} of the signal at P")
    if possible_alias_of:
        return Check(name, _num(alias_ratio), None, rule, FAIL,
                     f"This period is {float(alias_ratio):.2f} times that of stronger peak "
                     f"#{possible_alias_of}: most likely an alias of it.")
    v = _num(alias_half)
    if v is None:
        return Check(name, None, None, rule, INCONCLUSIVE,
                     "The signal at half the period is outside the searched range.")
    if v >= t.alias_half_fail:
        return Check(name, v, None, rule, FAIL,
                     f"The signal at half this period is {100 * v:.0f}% as strong: the true period "
                     "may be half of this one.")
    if v >= t.alias_half_watch:
        return Check(name, v, None, rule, INCONCLUSIVE,
                     f"The signal at half this period is {100 * v:.0f}% as strong (a clean signal "
                     "gives about 70%).")
    return Check(name, v, None, rule, PASS,
                 "No stronger signal at half or a multiple of this period.")


def catalogue_crossmatch(
    tic_id, period, toi_table: pd.DataFrame | None, t: Thresholds = DEFAULT
) -> Check:
    """Compare with known TOIs of this star (the same period or a simple multiple of it)."""
    name = "catalogue_crossmatch"
    rule = "pass: matches a confirmed/known planet; fail: matches a known false positive"
    if toi_table is None:
        return Check(name, None, None, rule, NOT_RUN, "No TOI catalogue was available.")
    rows = toi_table[toi_table["tid"] == int(tic_id)]
    if rows.empty:
        return Check(name, None, None, rule, INCONCLUSIVE,
                     "This star has no TOI: the signal is new, or has not been listed.")
    for row in rows.itertuples(index=False):
        for relation, ratio in RELATIONS.items():
            if abs(period / (ratio * float(row.pl_orbper)) - 1.0) < t.crossmatch_tolerance:
                disposition = str(row.tfopwg_disp)
                text = (f"Matches TOI {row.toi} ({disposition}), catalogue period "
                        f"{float(row.pl_orbper):.5f} d"
                        + ("" if relation == "same" else f", as a '{relation}' alias") + ".")
                if disposition in ("CP", "KP"):
                    return Check(name, float(row.pl_orbper), None, rule, PASS, text)
                if disposition in ("FP", "FA"):
                    return Check(name, float(row.pl_orbper), None, rule, FAIL, text)
                return Check(name, float(row.pl_orbper), None, rule, INCONCLUSIVE, text)
    listed = ", ".join(f"TOI {r.toi} ({float(r.pl_orbper):.3f} d)" for r in rows.itertuples())
    return Check(name, None, None, rule, INCONCLUSIVE,
                 f"The star has other TOIs ({listed}) but none at this period.")


def vet_features(
    row: dict, *, alias_half=None, possible_alias_of=None, alias_ratio=None,
    t: Thresholds = DEFAULT,
) -> list[Check]:
    """The feature-based checks, from a dict with the model's feature names."""
    return [
        signal_strength(row.get("snr"), t), transit_coverage(row.get("n_transits"), t),
        odd_even(row.get("odd_even_sigma"), row.get("snr"), t),
        secondary_eclipse(row.get("secondary_snr"), row.get("secondary_depth_ratio"), t),
        transit_shape(row.get("shape_ratio"), t),
        duration_plausibility(row.get("duration_ratio"), t),
        systematics_edges(row.get("edge_frac_in"), t),
        period_alias(alias_half, possible_alias_of, alias_ratio, t),
    ]


def summarise(checks: list[Check]) -> str:
    """One sentence: how many checks failed or were inconclusive, and which."""
    failed = [c.name for c in checks if c.status == FAIL]
    unsure = [c.name for c in checks if c.status == INCONCLUSIVE]
    ran = [c for c in checks if c.status != NOT_RUN]
    text = f"{len(ran) - len(failed) - len(unsure)} of {len(ran)} checks passed"
    if failed:
        text += f"; failed: {', '.join(failed)}"
    if unsure:
        text += f"; inconclusive: {', '.join(unsure)}"
    return text + "."