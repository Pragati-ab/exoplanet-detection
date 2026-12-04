"""Blind mode: features measured on the ephemeris that BLS found, not the catalogue's.

For a catalogue signal we run the BLS search on the star, find the BLS peak that corresponds to
the catalogue period (the same period, or a simple multiple or fraction of it), and measure
exactly the same 22 features at the BLS ephemeris. Eight BLS descriptors are added. The
catalogue period is used ONLY to pick which peak to describe and to record how well the search
recovered it; it is never a model input. Signals whose period BLS does not find are kept in the
output as unrecovered, so the recovery rate is reported rather than hidden.

In the real application there is no catalogue: every BLS peak is scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from transitlens.features.star import star_rows
from transitlens.preprocess.pipeline import StitchedLightCurve
from transitlens.search.bls import (
    BlsResult,
    alias_structure,
    bls_search,
    match_period,
)

ALIAS_COLUMNS = {
    "bls_alias_half": "1/2", "bls_alias_double": "2", "bls_alias_third": "1/3",
    "bls_alias_triple": "3", "bls_alias_two_thirds": "2/3", "bls_alias_three_halves": "3/2",
}
BLS_FEATURES = ["bls_snr", "bls_sde", *ALIAS_COLUMNS]
# Recorded for evaluation only; NOT model inputs.
BLIND_DIAGNOSTICS = [
    "recovered", "match_relation", "match_rank", "catalogue_period", "period_error_rel",
    "bls_period", "bls_depth_ppm", "bls_n_transits", "search_baseline_d", "bls_error",
]


def candidate_features(result: BlsResult, rank: int) -> dict:
    """The eight BLS descriptors of candidate number ``rank`` (0 = strongest)."""
    candidate = result.candidates[rank]
    structure = alias_structure(
        result.periods, np.where(np.isfinite(result.snr), result.snr, -np.inf), candidate.period
    )
    row = {"bls_snr": candidate.snr, "bls_sde": candidate.sde}
    row.update({column: structure[key] for column, key in ALIAS_COLUMNS.items()})
    return row


def blind_rows(
    lc: StitchedLightCurve, signals: pd.DataFrame, crowdsap: float | None = None,
    n_candidates: int = 5, tolerance: float = 0.01,
) -> list[dict]:
    """One row per catalogue signal of the star ``lc``. See the module docstring."""
    ids = ["toi", "tid", "tfopwg_disp", "label"]
    try:
        result = bls_search(lc.time, lc.flux, n_candidates=n_candidates)
    except ValueError as error:
        return [{**{c: getattr(s, c) for c in ids}, "recovered": False, "bls_error": str(error),
                 "catalogue_period": float(s.pl_orbper)} for s in signals.itertuples(index=False)]

    rows = []
    for position, signal in enumerate(signals.itertuples(index=False)):
        base = {c: getattr(signal, c) for c in ids}
        base.update(catalogue_period=float(signal.pl_orbper),
                    search_baseline_d=result.search_baseline_d, recovered=False, bls_error="")
        hit = match_period(result.candidates, float(signal.pl_orbper), tolerance)
        if hit is None:
            rows.append(base)
            continue
        rank, relation = hit
        candidate = result.candidates[rank]
        one = signals.iloc[[position]].copy()
        one["pl_orbper"], one["pl_tranmid"] = candidate.period, candidate.epoch  # BTJD is accepted
        one["pl_trandurh"] = candidate.duration_h
        features = star_rows(lc, one, crowdsap)[0]
        ratio = dict(zip(("same", "half", "double", "third", "triple", "two_thirds",
                          "three_halves"), (1.0, 0.5, 2.0, 1 / 3, 3.0, 2 / 3, 1.5), strict=True))
        expected = ratio[relation] * float(signal.pl_orbper)
        rows.append({
            **features, **candidate_features(result, rank),
            "recovered": True, "match_relation": relation, "match_rank": rank + 1,
            "catalogue_period": float(signal.pl_orbper),
            "period_error_rel": candidate.period / expected - 1.0,
            "bls_period": candidate.period, "bls_depth_ppm": candidate.depth_ppm,
            "bls_n_transits": candidate.n_transits, "search_baseline_d": result.search_baseline_d,
            "bls_error": "",
        })
    return rows
