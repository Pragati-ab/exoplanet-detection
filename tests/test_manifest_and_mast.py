from pathlib import Path

import pytest

from transitlens.data import manifest
from transitlens.data.mast import sector_of


def test_sector_of():
    name = "tess2018206045859-s0001-0000000261136679-0120-s_lc.fits"
    assert sector_of(Path(name)) == 1
    with pytest.raises(ValueError):
        sector_of(Path("not_a_tess_file.fits"))


def _make_file(directory, name, content=b"abc"):
    path = directory / name
    path.write_bytes(content)
    return path


def test_manifest_roundtrip_and_cache(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    fits = _make_file(tmp_path, "a.fits")
    manifest.record_download(111, "TIC 111", [fits], manifest_path=mpath)
    assert manifest.cached_files(111, mpath) == [fits]
    assert manifest.cached_files(999, mpath) == []


def test_missing_file_triggers_redownload(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    fits = _make_file(tmp_path, "a.fits")
    manifest.record_download(111, "TIC 111", [fits], manifest_path=mpath)
    fits.unlink()
    assert manifest.cached_files(111, mpath) == []


def test_tampered_file_raises(tmp_path):
    mpath = tmp_path / "manifest.jsonl"
    fits = _make_file(tmp_path, "a.fits")
    manifest.record_download(111, "TIC 111", [fits], manifest_path=mpath)
    fits.write_bytes(b"corrupted")
    with pytest.raises(manifest.IntegrityError):
        manifest.cached_files(111, mpath)