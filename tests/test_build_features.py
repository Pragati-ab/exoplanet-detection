"""End to end: raw arrays or FITS files -> preprocessing -> feature row."""
import numpy as np
import pandas as pd
import pytest

from transitlens.features import build
from transitlens.features.build import features_for_star
from transitlens.features.transit import ALL_FEATURES, phase_days
from transitlens.preprocess.cadences import select_usable

CADENCE = 2.0 / 1440.0
PERIOD, EPOCH, DURATION = 3.1, 1.2, 0.10


def _sector_arrays(start, seed):
    rng = np.random.default_rng(seed)
    time = start + np.arange(0, 25, CADENCE)
    flux = 1.0e4 * (1.0 + 5e-4 * rng.standard_normal(time.size))
    inside = np.abs(phase_days(time, PERIOD, EPOCH)) < DURATION / 2
    flux[inside] *= 1.0 - 2e-3
    return time, flux


def _write_sector(path, start, sector, seed):
    fits = pytest.importorskip("astropy.io.fits")
    time, flux = _sector_arrays(start, seed)
    primary = fits.PrimaryHDU()
    primary.header["SECTOR"] = sector
    primary.header["TICID"] = 11
    columns = fits.ColDefs([
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full(time.size, 5.0)),
        fits.Column(name="QUALITY", format="J", array=np.zeros(time.size, dtype=int)),
    ])
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    table.header["CROWDSAP"] = 0.95
    table.header["FLFRCSAP"] = 0.90
    fits.HDUList([primary, table]).writeto(path)
    return path


def _fake_loader(path):
    """Stands in for load_sector: the 'path' is just a (start, sector, seed) tuple."""
    start, sector, seed = path
    time, flux = _sector_arrays(start, seed)
    return select_usable(
        tic_id=11, sector=sector, time=time, flux=flux, flux_err=np.full(time.size, 5.0),
        quality=np.zeros(time.size, dtype=int), crowdsap=0.95, flfrcsap=0.90,
    )


def _signals():
    return pd.DataFrame({
        "toi": [1.01], "tid": [11], "tfopwg_disp": ["CP"], "label": [1],
        "pl_orbper": [PERIOD], "pl_tranmid": [EPOCH + 2457000.0], "pl_trandurh": [DURATION * 24],
        "st_tmag": [9.5], "st_teff": [5600.0], "st_logg": [4.4], "st_rad": [1.0],
    })


def test_features_for_star_without_fits_io(monkeypatch):
    monkeypatch.setattr(build, "load_sector", _fake_loader)
    row = features_for_star(_signals(), [(0.0, 1, 1), (28.0, 2, 2)])[0]
    assert row["usable"] and row["snr"] > 15
    assert row["depth_ppm"] == pytest.approx(2000, rel=0.25)  # detrending suppresses a little
    assert row["crowdsap"] == pytest.approx(0.95)
    assert row["n_sectors"] == 2


def test_features_for_star_from_files(tmp_path):
    files = [
        _write_sector(tmp_path / "a_lc.fits", 0.0, 1, seed=1),
        _write_sector(tmp_path / "b_lc.fits", 28.0, 2, seed=2),
    ]
    row = features_for_star(_signals(), files)[0]
    assert row["usable"] and row["snr"] > 15
    assert row["depth_ppm"] == pytest.approx(2000, rel=0.25)
    assert row["crowdsap"] == pytest.approx(0.95)
    assert row["n_sectors"] == 2
    assert set(ALL_FEATURES) <= set(row)


def test_no_files_is_an_error():
    with pytest.raises(FileNotFoundError):
        features_for_star(pd.DataFrame(), [])

def test_index_raw_files_groups_by_star_and_ignores_unfinished_files(tmp_path):
    names = [
        "tess2018319095959-s0005-0000000306472057-0125-s_lc.fits",
        "tess2020133194932-s0025-0000000306472057-0182-s_lc.fits",
        "tess2020133194932-s0025-0000000000000011-0182-s_lc.fits",
        "tess2020133194932-s0025-0000000000000012-0182-s_lc.fits.part",
        "tess2020133194932-s0025-0000000000000013-0182-s_tp.fits",
    ]
    for i, name in enumerate(names):
        folder = tmp_path / "mastDownload" / "TESS" / f"dir{i}"
        folder.mkdir(parents=True)
        (folder / name).write_bytes(b"x")
    index = build.index_raw_files(tmp_path)
    assert sorted(index) == [11, 306472057]
    assert [p.name.split("-")[1] for p in index[306472057]] == ["s0005", "s0025"]