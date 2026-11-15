"""The whole preprocessing chain for one star.

For each sector: usable cadences -> normalise -> detrend (per segment) -> clip upward
outliers. Then all sectors are stitched in time order. Every sector gets a log row that
accounts for every cadence, from raw rows to final points.

Loading FITS files is deliberately NOT done here (see ``load.py``), so this module is pure
NumPy/pandas and can be tested without data files.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from transitlens.preprocess.cadences import CadenceReport, SectorLightCurve
from transitlens.preprocess.clip import DEFAULT_CLIP_SIGMA, clip_upward
from transitlens.preprocess.detrend import (
    DEFAULT_MIN_POINTS,
    DEFAULT_WINDOW_DAYS,
    DetrendedSector,
    detrend_sector,
)
from transitlens.preprocess.normalise import normalise_sector
from transitlens.preprocess.segments import DEFAULT_MAX_GAP_DAYS


@dataclass(frozen=True)
class PipelineConfig:
    window: float = DEFAULT_WINDOW_DAYS  # running-median window, days
    max_gap: float = DEFAULT_MAX_GAP_DAYS  # gap above which a new segment starts, days
    min_points: int = DEFAULT_MIN_POINTS  # shorter segments are dropped
    clip_sigma: float = DEFAULT_CLIP_SIGMA  # upward clipping threshold, robust sigmas


@dataclass(frozen=True)
class SectorLog:
    """Where every cadence of one sector went. The counts must add up exactly."""

    sector: int
    n_rows: int
    n_no_time: int
    n_no_flux: int
    n_flagged: int
    n_short_segments: int  # dropped: their segment had fewer than min_points cadences
    n_clipped: int  # dropped: upward outliers
    n_final: int
    n_segments: int
    scale: float | None  # sector median flux in e-/s (None if nothing was usable)
    crowdsap: float | None
    flfrcsap: float | None

    def __post_init__(self) -> None:
        removed = (
            self.n_no_time + self.n_no_flux + self.n_flagged
            + self.n_short_segments + self.n_clipped
        )
        if removed + self.n_final != self.n_rows:
            raise ValueError(
                f"Sector {self.sector}: {removed} removed + {self.n_final} kept "
                f"!= {self.n_rows} rows"
            )

    @property
    def final_fraction(self) -> float:
        return self.n_final / self.n_rows if self.n_rows else float("nan")


@dataclass(frozen=True)
class StitchedLightCurve:
    """All sectors of one star, detrended and joined in time order."""

    tic_id: int
    time: np.ndarray  # BTJD, strictly increasing
    flux: np.ndarray  # detrended relative flux, about 1
    flux_err: np.ndarray
    sector: np.ndarray  # sector number of each cadence
    edge_distance: np.ndarray  # days to the nearest end of the cadence's segment
    config: PipelineConfig

    def __len__(self) -> int:
        return len(self.time)


def process_sector(
    curve: SectorLightCurve, report: CadenceReport, config: PipelineConfig | None = None
) -> tuple[DetrendedSector | None, SectorLog]:
    """Normalise, detrend and clip one sector. Returns (None, log) if nothing was usable."""
    config = config or PipelineConfig()
    if curve.sector != report.sector or len(curve) != report.n_usable:
        raise ValueError(f"Cadence report does not match the light curve of sector {curve.sector}")

    if len(curve) == 0:
        log = SectorLog(
            sector=curve.sector, n_rows=report.n_rows, n_no_time=report.n_no_time,
            n_no_flux=report.n_no_flux, n_flagged=report.n_flagged, n_short_segments=0,
            n_clipped=0, n_final=0, n_segments=0, scale=None,
            crowdsap=curve.crowdsap, flfrcsap=curve.flfrcsap,
        )
        return None, log

    normalised = normalise_sector(curve)
    detrended = detrend_sector(normalised, config.window, config.max_gap, config.min_points)
    clipped = clip_upward(detrended, config.clip_sigma)
    log = SectorLog(
        sector=curve.sector, n_rows=report.n_rows, n_no_time=report.n_no_time,
        n_no_flux=report.n_no_flux, n_flagged=report.n_flagged,
        n_short_segments=clipped.n_dropped, n_clipped=clipped.n_clipped,
        n_final=len(clipped), n_segments=len(clipped.segments), scale=normalised.scale,
        crowdsap=curve.crowdsap, flfrcsap=curve.flfrcsap,
    )
    return clipped, log


def stitch(parts: list[DetrendedSector], config: PipelineConfig | None = None) -> StitchedLightCurve:
    """Join detrended sectors of ONE star in time order."""
    config = config or PipelineConfig()
    parts = [p for p in parts if len(p) > 0]
    if not parts:
        raise ValueError("no usable data in any sector")
    if len({p.tic_id for p in parts}) != 1:
        raise ValueError("cannot stitch light curves of different stars")
    parts = sorted(parts, key=lambda p: p.time[0])

    time = np.concatenate([p.time for p in parts])
    if not np.all(np.diff(time) > 0):
        raise ValueError("sectors overlap in time or contain duplicate timestamps")
    return StitchedLightCurve(
        tic_id=parts[0].tic_id,
        time=time,
        flux=np.concatenate([p.flux for p in parts]),
        flux_err=np.concatenate([p.flux_err for p in parts]),
        sector=np.concatenate([np.full(len(p), p.sector, dtype=int) for p in parts]),
        edge_distance=np.concatenate([p.edge_distance for p in parts]),
        config=config,
    )


def process_star(
    loaded: list[tuple[SectorLightCurve, CadenceReport]], config: PipelineConfig | None = None
) -> tuple[StitchedLightCurve, list[SectorLog]]:
    """Run every sector through the chain and stitch. Logs come back sorted by sector."""
    config = config or PipelineConfig()
    parts: list[DetrendedSector] = []
    logs: list[SectorLog] = []
    for curve, report in loaded:
        detrended, log = process_sector(curve, report, config)
        logs.append(log)
        if detrended is not None:
            parts.append(detrended)
    return stitch(parts, config), sorted(logs, key=lambda log: log.sector)


def log_table(logs: list[SectorLog]) -> pd.DataFrame:
    """One row per sector, with the percentage of raw rows that survived."""
    rows = [{**asdict(log), "final_%": round(100 * log.final_fraction, 1)} for log in logs]
    return pd.DataFrame(rows).sort_values("sector").reset_index(drop=True)