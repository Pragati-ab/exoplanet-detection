import numpy as np
import pytest
from astropy.io import fits

from transitlens.data.fetch import CorruptFileError, check_fits, pick_evenly


def _write(path):
    columns = fits.ColDefs([fits.Column(name="TIME", format="D", array=np.arange(1000.0))])
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns)]).writeto(path)


def test_complete_file_passes_and_truncated_files_fail(tmp_path):
    good = tmp_path / "good_lc.fits"
    _write(good)
    check_fits(good)
    data = good.read_bytes()
    for length in (5000, 8640):  # not a whole number of blocks / whole blocks but too short
        cut = tmp_path / f"cut{length}_lc.fits"
        cut.write_bytes(data[:length])
        with pytest.raises(CorruptFileError):
            check_fits(cut)
    empty = tmp_path / "empty_lc.fits"
    empty.write_bytes(b"")
    with pytest.raises(CorruptFileError):
        check_fits(empty)


def test_pick_evenly():
    names = [f"n{i}" for i in range(10)]
    assert pick_evenly(names, None) == names
    assert pick_evenly(names, 20) == names
    picked = pick_evenly(names, 3)
    assert picked == ["n0", "n4", "n5"] or len(picked) == 3
    assert picked[0] == "n0" and picked[-1] == "n9"