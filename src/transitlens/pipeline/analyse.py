"""From a TIC ID to a report: download, preprocess, BLS search, features, probability.

``analyse_light_curve`` is the pure core (no files, no network) and is what the tests exercise.
``analyse_star`` wraps it with the downloading, the TIC lookup and the saved blind-mode model.

Every one of the strongest BLS peaks is scored, not only the first, because the strongest peak
is often an alias (half or double) of the true period. Peaks that are simple multiples or
fractions of a stronger peak are flagged, not hidden.

What the probability means: how much the signal resembles the planets and false positives in
the TOI catalogue that the model was trained on. It is not the probability that a planet exists,
and it was never trained on the ordinary noise peaks of stars without any TOI.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from transitlens import config
from transitlens.explain.occlusion import explain_row
from transitlens.features.star import mean_crowdsap, star_rows
from transitlens.preprocess.pipeline import StitchedLightCurve
from transitlens.search.bls import RELATIONS, BlsResult, alias_structure, bls_search
from transitlens.vetting import checks as vetting

DEFAULT_MODEL_PATH = config.PROJECT_ROOT / "results" / "transitlens_blind_model.joblib"
ALIAS_TOLERANCE = 0.01
SCOPE_NOTE = (
    "The probability measures resemblance to signals in the TOI catalogue (confirmed or known "
    "planets against false positives). It is not the probability that a planet exists, and the "
    "model has not been trained on ordinary noise peaks of stars without a TOI."
)


@dataclass
class CandidateReport:
    rank: int  # 1 = strongest BLS peak
    period_d: float
    epoch_btjd: float
    duration_h: float
    depth_ppm: float
    snr: float
    n_transits: int
    probability: float | None  # None when the features could not be measured
    usable: bool
    reason: str  # why the features could not be measured, else ""
    possible_alias_of: int | None  # rank of a stronger peak this one is a multiple/fraction of
    alias_ratio: float | None  # this period / that peak's period
    aliases: dict[str, float]  # BLS SNR at simple ratios of this period, relative to this peak
    features: dict[str, float]
    vetting: list[dict] = field(default_factory=list)  # one entry per check (see vetting.checks)
    vetting_summary: str = ""
    explanation: dict = field(default_factory=dict)  # feature effects on the probability


@dataclass
class StarReport:
    tic_id: int
    n_sectors: int
    n_cadences: int
    baseline_d: float
    search_baseline_d: float
    stellar: dict[str, float]
    sde: float
    candidates: list[CandidateReport] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return _clean(asdict(self))


def _clean(value):
    """Make a structure JSON-safe: NaN and infinity become None, numpy scalars plain numbers."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


# Ratios that mark a weaker peak as an alias of a stronger one. The search's own relations plus
# higher whole multiples: a strong short-period signal also shows up at 4, 5 and 6 times its period.
ALIAS_RATIOS = [r for name, r in RELATIONS.items() if name != "same"] + [4.0, 5.0, 6.0]


def find_alias_of(periods: list[float]) -> list[tuple[int | None, float | None]]:
    """For each period, the rank (1-based) of the first stronger peak it is a simple multiple or
    fraction of, and the period ratio. ``periods`` is in order of strength."""
    out: list[tuple[int | None, float | None]] = []
    for j, period in enumerate(periods):
        found: tuple[int | None, float | None] = (None, None)
        for i in range(j):
            ratio = period / periods[i]
            if any(abs(ratio / r - 1.0) < ALIAS_TOLERANCE for r in ALIAS_RATIOS):
                found = (i + 1, ratio)
                break
        out.append(found)
    return out


def _signal_table(result: BlsResult, tic_id: int, stellar: dict) -> pd.DataFrame:
    """One row per BLS peak, in the layout star_rows expects (the BLS ephemeris, no catalogue)."""
    return pd.DataFrame({
        "toi": [float(rank) for rank in range(1, len(result.candidates) + 1)],
        "tid": tic_id, "tfopwg_disp": "", "label": -1,
        "pl_orbper": [c.period for c in result.candidates],
        "pl_tranmid": [c.epoch for c in result.candidates],  # BTJD is accepted
        "pl_trandurh": [c.duration_h for c in result.candidates],
        "st_tmag": stellar.get("tmag", np.nan), "st_teff": stellar.get("teff", np.nan),
        "st_logg": stellar.get("logg", np.nan), "st_rad": stellar.get("rad", np.nan),
    })


def analyse_light_curve(
    lc: StitchedLightCurve, tic_id: int, stellar: dict[str, float],
    score: Callable[[pd.DataFrame], np.ndarray], crowdsap: float | None = None,
    n_candidates: int = 5, n_sectors: int | None = None,
    toi_table: pd.DataFrame | None = None, dump_times: np.ndarray | None = None,
    reference: dict[str, float] | None = None, model_features: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[StarReport, BlsResult | None]:
    """Search, measure, score and vet one preprocessed star. ``score`` maps a feature table to
    probabilities (one per row). ``toi_table`` (columns tid, toi, pl_orbper, tfopwg_disp) and
    ``dump_times`` (momentum-dump times, BTJD) enable the two checks that need them. ``reference``
    (typical value of each model feature) and ``model_features`` enable the per-signal
    explanation of the probability."""
    sectors = int(np.unique(lc.sector).size) if n_sectors is None else n_sectors
    report = StarReport(
        tic_id=int(tic_id), n_sectors=sectors, n_cadences=len(lc),
        baseline_d=float(lc.time[-1] - lc.time[0]) if len(lc) else 0.0,
        search_baseline_d=float("nan"), stellar=dict(stellar), sde=float("nan"),
        notes=[SCOPE_NOTE],
    )
    if not any(math.isfinite(v) for v in stellar.values()):
        report.notes.append("No stellar parameters were available; duration plausibility and "
                            "brightness inputs are missing, which lowers the model's reliability.")
    if progress:
        progress("search")
    try:
        result = bls_search(lc.time, lc.flux, n_candidates=n_candidates)
    except ValueError as error:
        report.notes.append(f"The transit search could not run: {error}")
        return report, None
    report.search_baseline_d, report.sde = result.search_baseline_d, result.sde
    if not result.candidates:
        report.notes.append("No periodic signal with at least two transits was found.")
        return report, result
    if sectors == 1:
        report.notes.append("Only one sector of data: long-period signals cannot be found.")

    if progress:
        progress("score")
    rows = star_rows(lc, _signal_table(result, tic_id, stellar), crowdsap)
    table = pd.DataFrame(rows)
    usable = table["usable"].astype(bool).to_numpy()
    probability = np.full(len(table), np.nan)
    if usable.any():
        probability[usable] = np.asarray(score(table[usable].reset_index(drop=True)), dtype=float)
    alias_of = find_alias_of([c.period for c in result.candidates])
    snr_curve = np.where(np.isfinite(result.snr), result.snr, -np.inf)
    for index, candidate in enumerate(result.candidates):
        row = rows[index]
        keep = {k: v for k, v in row.items() if k not in ("toi", "tid", "tfopwg_disp", "label")}
        aliases = alias_structure(result.periods, snr_curve, candidate.period)
        explanation = {}
        if reference and model_features and usable[index]:
            explanation = explain_row(score, table.iloc[[index]].reset_index(drop=True),
                                      model_features, reference)
        results = vetting.vet_features(
            row, alias_half=aliases.get("1/2"), possible_alias_of=alias_of[index][0],
            alias_ratio=alias_of[index][1])
        results.append(vetting.momentum_dumps(
            candidate.epoch, candidate.period, candidate.duration_h / 24.0,
            (float(lc.time[0]), float(lc.time[-1])), dump_times, observed_time=lc.time))
        results.append(vetting.catalogue_crossmatch(tic_id, candidate.period, toi_table))
        report.candidates.append(CandidateReport(
            rank=index + 1, period_d=candidate.period, epoch_btjd=candidate.epoch,
            duration_h=candidate.duration_h, depth_ppm=candidate.depth_ppm, snr=candidate.snr,
            n_transits=candidate.n_transits,
            probability=float(probability[index]) if usable[index] else None,
            usable=bool(usable[index]), reason=str(row.get("reason") or ""),
            possible_alias_of=alias_of[index][0], alias_ratio=alias_of[index][1],
            aliases=aliases, features=keep,
            vetting=[c.to_dict() for c in results], vetting_summary=vetting.summarise(results),
            explanation=explanation,
        ))
    return report, result


def load_model(path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    """The saved blind-mode model bundle. Refuses a model that is not blind-mode."""
    import joblib

    bundle = joblib.load(path)
    if bundle.get("mode") != "blind":
        raise ValueError(f"{path} is not a blind-mode model (mode={bundle.get('mode')!r})")
    return bundle


def _download(tic_id: int, max_sectors: int | None) -> list[Path]:
    from transitlens.data.fetch import download_light_curves

    return download_light_curves(tic_id, max_sectors=max_sectors)


def _stitch_files(files: list[Path]) -> tuple[StitchedLightCurve, float | None, int]:
    from transitlens.preprocess.load import load_sector
    from transitlens.preprocess.pipeline import process_star

    stitched, logs = process_star([load_sector(path) for path in files])
    return stitched, mean_crowdsap(logs), len(files)


def _toi_table() -> pd.DataFrame | None:
    """The newest TOI snapshot in data/external, or None."""
    needed = {"tid", "toi", "pl_orbper", "tfopwg_disp"}
    for path in sorted(config.EXTERNAL_DIR.glob("toi_*.csv"), reverse=True):
        table = pd.read_csv(path)
        if needed <= set(table.columns):
            return table
    return None


def _dump_times(files: list[Path]) -> np.ndarray:
    from transitlens.preprocess.load import load_momentum_dump_times

    return np.sort(np.concatenate([load_momentum_dump_times(path) for path in files]))


def _tic_parameters(tic_id: int) -> dict[str, float]:
    from transitlens.data.tic import fetch_tic_parameters

    return fetch_tic_parameters(tic_id)


def analyse_star(
    tic_id: int, model_path: Path | str = DEFAULT_MODEL_PATH, *, files: list[Path] | None = None,
    max_sectors: int | None = None, n_candidates: int = 5, bundle: dict | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[StarReport, BlsResult | None, StitchedLightCurve]:
    """The whole chain for one TIC ID. ``files`` skips the download (for stars already on disk);
    ``bundle`` is an already loaded model (a service loads it once). ``progress`` is called with
    the stage names download, clean, stellar, search and score as the work reaches them."""
    def tell(stage: str) -> None:
        if progress:
            progress(stage)

    bundle = bundle if bundle is not None else load_model(model_path)
    tell("download")
    files = files if files is not None else _download(int(tic_id), max_sectors)
    tell("clean")
    lc, crowdsap, n_sectors = _stitch_files(files)
    tell("stellar")
    notes = []
    try:
        stellar = _tic_parameters(int(tic_id))
    except Exception as error:  # noqa: BLE001  (network, missing star: carry on without)
        stellar = {}
        notes.append(f"TIC lookup failed ({error}).")
    try:
        dumps = _dump_times(files)
    except Exception as error:  # noqa: BLE001  (the check is then reported as not run)
        dumps = None
        notes.append(f"Momentum-dump times could not be read ({error}).")
    try:
        toi_table = _toi_table()
    except Exception as error:  # noqa: BLE001
        toi_table = None
        notes.append(f"The TOI catalogue could not be read ({error}).")
    reference = bundle.get("reference")
    if not reference:
        notes.append("This model file has no reference values, so the probability is not "
                     "explained (run scripts/add_model_reference.py).")
    report, result = analyse_light_curve(
        lc, int(tic_id), stellar, bundle["model"].predict_proba, crowdsap, n_candidates,
        n_sectors, toi_table, dumps, reference, bundle.get("features"), progress,
    )
    report.notes.extend(notes)
    return report, result, lc
