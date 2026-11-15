"""FITS reading tests. They write small synthetic FITS files, so they need astropy."""
import hashlib

import numpy as np
import pytest

fits = pytest.importorskip("astropy.io.fits")

from transitlens.preprocess.load import load_sector


def _write_fits(path, time, flux, flux_err, quality, sector=7, tic=123, with_crowding=True):
    primary = fits.PrimaryHDU()
    primary.header["SECTOR"] = sector
    primary.header["TICID"] = tic
    columns = fits.ColDefs(
        [
            fits.Column(name="TIME", format="D", array=time),
            fits.Column(name="PDCSAP_FLUX", format="E", array=flux),
            fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=flux_err),
            fits.Column(name="QUALITY", format="J", array=quality),
        ]
    )
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    if with_crowding:
        table.header["CROWDSAP"] = 0.98
        table.header["FLFRCSAP"] = 0.95
    fits.HDUList([primary, table]).writeto(path)


def _arrays():
    time = np.arange(10, dtype=float)
    flux = 100.0 + np.arange(10, dtype=float)
    flux_err = np.full(10, 0.5)
    quality = np.array([0, 8, 0, 128, 4096, 512, 0, 0, 160, 0])
    time[[1, 6]] = np.nan
    flux[[1, 2]] = np.nan
    flux_err[9] = np.nan
    return time, flux, flux_err, quality


@pytest.fixture
def synthetic_file(tmp_path):
    path = tmp_path / "synthetic_lc.fits"
    _write_fits(path, *_arrays())
    return path


def test_load_sector_report_and_values(synthetic_file):
    curve, report = load_sector(synthetic_file)
    assert (report.sector, report.n_rows, report.n_usable) == (7, 10, 4)
    assert (report.n_no_time, report.n_no_flux, report.n_flagged) == (2, 1, 3)
    np.testing.assert_array_equal(curve.time, [0.0, 4.0, 7.0, 9.0])
    np.testing.assert_array_equal(curve.flux, [100.0, 104.0, 107.0, 109.0])
    assert curve.tic_id == 123
    assert curve.crowdsap == pytest.approx(0.98)
    assert curve.flfrcsap == pytest.approx(0.95)


def test_arrays_are_native_and_survive_file_close(synthetic_file):
    curve, _ = load_sector(synthetic_file)
    for array in (curve.time, curve.flux, curve.flux_err):
        assert array.dtype == np.float64
        assert array.dtype.isnative
    assert float(curve.flux.sum()) == pytest.approx(100.0 + 104.0 + 107.0 + 109.0)


def test_loading_never_modifies_the_file(synthetic_file):
    before = hashlib.sha256(synthetic_file.read_bytes()).hexdigest()
    load_sector(synthetic_file)
    assert hashlib.sha256(synthetic_file.read_bytes()).hexdigest() == before


def test_missing_crowding_keywords_become_none(tmp_path):
    path = tmp_path / "no_crowding_lc.fits"
    _write_fits(path, *_arrays(), with_crowding=False)
    curve, _ = load_sector(path)
    assert curve.crowdsap is None
    assert curve.flfrcsap is None