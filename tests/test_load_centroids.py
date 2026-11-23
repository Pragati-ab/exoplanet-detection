"""Reading MOM_CENTR1/2 from a FITS file. Needs astropy (skipped without it)."""
import numpy as np
import pytest

fits = pytest.importorskip("astropy.io.fits")

from transitlens.preprocess.load import load_sector_centroids


def _write(path, with_centroid=True):
    time = np.array([0.0, 1.0, np.nan, 3.0, 4.0, 5.0])
    col = np.array([10.0, 11.0, 12.0, np.nan, 14.0, 15.0])
    row = np.array([20.0, 21.0, 22.0, 23.0, 24.0, 25.0])
    quality = np.array([0, 0, 0, 0, 128, 4096])  # 128 is masked, 4096 is not
    columns = [
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="QUALITY", format="J", array=quality),
    ]
    if with_centroid:
        columns += [fits.Column(name="MOM_CENTR1", format="D", array=col),
                    fits.Column(name="MOM_CENTR2", format="D", array=row)]
    primary = fits.PrimaryHDU()
    primary.header["SECTOR"] = 3
    primary.header["TICID"] = 9
    table = fits.BinTableHDU.from_columns(fits.ColDefs(columns), name="LIGHTCURVE")
    fits.HDUList([primary, table]).writeto(path)


def test_centroids_are_selected_like_the_flux_cadences(tmp_path):
    path = tmp_path / "x_lc.fits"
    _write(path)
    time, col, row = load_sector_centroids(path)
    np.testing.assert_array_equal(time, [0.0, 1.0, 5.0])
    np.testing.assert_array_equal(col, [10.0, 11.0, 15.0])
    np.testing.assert_array_equal(row, [20.0, 21.0, 25.0])
    assert time.dtype == np.float64 and time.flags.owndata


def test_a_file_without_centroid_columns_is_an_error(tmp_path):
    path = tmp_path / "y_lc.fits"
    _write(path, with_centroid=False)
    with pytest.raises(KeyError):
        load_sector_centroids(path)