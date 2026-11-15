"""Thread-safe download of SPOC 2-min light curves: plain HTTP, verified, atomic.

No library progress bars (they broke under threads) and no FITS parsing by lightkurve.
Each file is written to ``<name>.part``, checked, then renamed, so an interrupted download
never leaves a truncated file under its real name.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

from transitlens import config
from transitlens.data import manifest, mast

DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"
FITS_BLOCK = 2880  # a complete FITS file is a whole number of 2880-byte blocks


class CorruptFileError(RuntimeError):
    """The file is incomplete or unreadable."""


def check_fits(path: Path) -> None:
    """Raise CorruptFileError unless ``path`` is a complete, readable light-curve file."""
    size = path.stat().st_size
    if size == 0 or size % FITS_BLOCK:
        raise CorruptFileError(f"{path.name}: {size} bytes is not a whole number of FITS blocks")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*truncated.*")
            with fits.open(path, mode="readonly") as hdul:
                float(np.nansum(hdul[1].data["TIME"]))  # forces the table to be read
    except Exception as exc:
        raise CorruptFileError(f"{path.name}: {exc!r}") from exc


def light_curve_names(results) -> list[str]:
    """File names of the light curves in a lightkurve search result, in time order."""
    table = results.table
    if "productFilename" in table.colnames:
        names = [str(n) for n in table["productFilename"]]
    elif "dataURI" in table.colnames:
        names = [str(u).rsplit("/", 1)[-1] for u in table["dataURI"]]
    else:
        raise RuntimeError(f"No file names in the search result; columns: {table.colnames}")
    return sorted({n for n in names if n.endswith("_lc.fits")})


def pick_evenly(names: list[str], max_n: int | None) -> list[str]:
    """At most ``max_n`` names, spread evenly over the list (deterministic)."""
    if max_n is None or len(names) <= max_n:
        return names
    index = np.unique(np.round(np.linspace(0, len(names) - 1, max_n)).astype(int))
    return [names[i] for i in index]


def destination(name: str) -> Path:
    """Same layout lightkurve used: raw/mastDownload/TESS/<stem>/<file>."""
    return config.RAW_DIR / "mastDownload" / "TESS" / name.removesuffix("_lc.fits") / name


def _download_file(name: str, target: Path, timeout: float = 120.0) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        params = {"uri": f"mast:TESS/product/{name}"}
        with requests.get(DOWNLOAD_URL, params=params, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for block in response.iter_content(1 << 20):
                    handle.write(block)
        check_fits(partial)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def download_light_curves(
    tic_id: int, query: str = "", max_sectors: int | None = None, refresh: bool = False
) -> list[Path]:
    """Download (or reuse verified cached) 2-min SPOC light curves of one star."""
    config.ensure_dirs()
    if not refresh:
        cached = manifest.cached_files(tic_id)
        if cached:
            return cached

    names = pick_evenly(light_curve_names(mast.search_spoc_2min(tic_id)), max_sectors)
    if not names:
        raise mast.NoDataError(f"No SPOC 2-minute light curves found for TIC {tic_id}.")

    files = []
    for name in names:
        target = destination(name)
        if target.exists():
            try:
                check_fits(target)
            except CorruptFileError:
                target.unlink()
        if not target.exists():
            _download_file(name, target)
        files.append(target)
    manifest.record_download(tic_id, query or f"TIC {tic_id}", files)
    return files