"""Search and download SPOC 2-minute light curves from MAST."""
from __future__ import annotations

import re
from pathlib import Path

import lightkurve as lk

from transitlens import config
from transitlens.data import manifest

_SECTOR_RE = re.compile(r"-s(\d{4})-")


class NoDataError(LookupError):
    """MAST has no SPOC 2-minute light curve for this target."""


def sector_of(path: Path) -> int:
    """Sector number from a SPOC filename such as tess2018206045859-s0001-...-0120-s_lc.fits."""
    match = _SECTOR_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot read sector from filename: {path.name}")
    return int(match.group(1))


def local_files(tic_id: int) -> list[Path]:
    """SPOC 2-min light-curve files for a TIC already present under data/raw."""
    return sorted(config.RAW_DIR.rglob(f"tess*-s*-{int(tic_id):016d}-*_lc.fits"))


def search_spoc_2min(tic_id: int) -> lk.SearchResult:
    return lk.search_lightcurve(
        f"TIC {int(tic_id)}", mission="TESS", author="SPOC", exptime=120
    )


def download_spoc_2min(tic_id: int, query: str = "", refresh: bool = False) -> list[Path]:
    """Download (or reuse verified cached) SPOC 2-min light curves; record provenance."""
    config.ensure_dirs()
    if not refresh:
        cached = manifest.cached_files(tic_id)
        if cached:
            return cached

    results = search_spoc_2min(tic_id)
    if len(results) == 0:
        raise NoDataError(f"No SPOC 2-minute light curves found for TIC {tic_id}.")

    results.download_all(download_dir=str(config.RAW_DIR))
    files = local_files(tic_id)
    if not files:
        raise RuntimeError(f"Download finished but no files found under {config.RAW_DIR}.")

    manifest.record_download(tic_id, query or f"TIC {tic_id}", files)
    return files