import numpy as np
import pandas as pd
import pytest

from transitlens.data import sample


def _toi(rows):
    columns = ["toi", "tid", "tfopwg_disp", "pl_orbper", "pl_tranmid", "pl_trandurh",
               "pl_trandep", "st_tmag", "st_teff", "st_logg", "st_rad", "sectors"]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def toi_table():
    ok = (1.5, 2459000.0, 2.0, 5000.0, 10.0, 5800.0, 4.4, 1.0, "1,2")
    return _toi([
        (1.01, 11, "CP", *ok),
        (2.01, 12, "KP", *ok),
        (3.01, 13, "FP", *ok),
        (4.01, 14, "FA", *ok),
        (5.01, 15, "PC", *ok),      # unresolved: not used
        (6.01, 16, "APC", *ok),     # unresolved: not used
        (7.01, 17, None, *ok),      # unlabelled: not used
        (8.01, 18, "CP", np.nan, 2459000.0, 2.0, 5000.0, 10.0, 5800.0, 4.4, 1.0, "1"),  # no period
        (9.01, 19, "FP", 1.5, np.nan, 2.0, 5000.0, 10.0, 5800.0, 4.4, 1.0, "1"),        # no epoch
        (10.01, 20, "KP", 1.5, 2459000.0, 0.0, 5000.0, 10.0, 5800.0, 4.4, 1.0, "1"),    # zero dur.
    ])


def test_select_labelled_keeps_only_labelled_rows_with_an_ephemeris(toi_table):
    selected, counts = sample.select_labelled(toi_table)
    assert counts == {"n_labelled": 7, "n_no_ephemeris": 3, "n_selected": 4}
    assert list(selected["tid"]) == [11, 12, 13, 14]
    assert list(selected["label"]) == [1, 1, 0, 0]
    assert selected["tid"].dtype.kind == "i"


def test_depth_is_renamed_so_it_is_not_mistaken_for_a_feature(toi_table):
    selected, _ = sample.select_labelled(toi_table)
    assert "pl_trandep" not in selected.columns
    assert "ref_depth_ppm" in selected.columns
    assert {"pl_orbper", "pl_tranmid", "pl_trandurh", "st_tmag", "st_teff"} <= set(selected.columns)


def test_missing_columns_are_reported():
    with pytest.raises(ValueError, match="pl_tranmid"):
        sample.select_labelled(pd.DataFrame({"tid": [1], "toi": [1.0], "tfopwg_disp": ["CP"]}))


# ------------------------------------------------------------ availability

def _obs():
    return pd.DataFrame({
        "target_name": ["11", "11", "11", "12", "12", "13", "TIC 14", "15"],
        "sequence_number": [1, 2, 2, 5, 6, 7, 8, 9],
        "t_exptime": [120.0, 120.0, 120.0, 20.0, 120.0, 600.0, 120.0, 120.0],
        "provenance_name": ["SPOC", "SPOC", "SPOC", "SPOC", "SPOC", "SPOC", "SPOC", "QLP"],
    })


def test_parse_availability_keeps_only_spoc_two_minute_data():
    result = sample.parse_availability(_obs()).set_index("tid")
    assert result.loc[11, "sectors_2min"] == [1, 2]  # duplicate sector 2 is counted once
    assert result.loc[11, "n_sectors_2min"] == 2
    assert result.loc[12, "sectors_2min"] == [6]  # the 20-second sector is excluded
    assert result.loc[14, "n_sectors_2min"] == 1  # "TIC 14" is understood
    assert 13 not in result.index  # only 600 s data
    assert 15 not in result.index  # QLP, not SPOC


def test_parse_availability_reports_missing_columns():
    with pytest.raises(ValueError, match="t_exptime"):
        sample.parse_availability(pd.DataFrame({"target_name": ["1"], "sequence_number": [1]}))


def test_parse_availability_of_nothing_is_an_empty_table():
    empty = _obs().iloc[0:0]
    result = sample.parse_availability(empty)
    assert result.empty and list(result.columns) == ["tid", "sectors_2min", "n_sectors_2min"]


def test_attach_availability_and_summary(toi_table):
    selected, _ = sample.select_labelled(toi_table)
    merged = sample.attach_availability(selected, sample.parse_availability(_obs()))
    by_tid = merged.set_index("tid")
    assert by_tid.loc[11, "n_sectors_2min"] == 2
    assert by_tid.loc[11, "sectors_2min"] == "1,2"
    assert by_tid.loc[13, "n_sectors_2min"] == 0
    assert by_tid.loc[13, "sectors_2min"] == ""
    assert len(merged) == len(selected)

    summary = sample.summarize(merged, mb_per_sector=2.0)
    assert summary["signals_total"] == 4
    assert summary["signals_with_data"] == 3  # stars 11 (CP), 12 (KP) and 14 (FA)
    assert (summary["positive_signals"], summary["negative_signals"]) == (2, 1)
    assert summary["stars_with_data"] == 3
    assert summary["total_sectors"] == 4  # 2 + 1 + 1
    assert summary["estimated_download_gb"] == pytest.approx(0.0, abs=0.05)


# ------------------------------------------------------------ download order

def _stars(n_positive, n_negative, n_mixed):
    rows = []
    tid = 1
    for _ in range(n_positive):
        rows.append((tid, 1))
        tid += 1
    for _ in range(n_negative):
        rows.append((tid, 0))
        tid += 1
    for _ in range(n_mixed):
        rows += [(tid, 1), (tid, 0)]
        tid += 1
    return pd.DataFrame(rows, columns=["tid", "label"])


def test_download_order_covers_every_star_once_and_is_reproducible():
    stars = _stars(30, 50, 10)
    order = sample.download_order(stars, seed=3)
    assert sorted(order) == sorted(stars["tid"].unique())
    assert order == sample.download_order(stars, seed=3)
    assert order != sample.download_order(stars, seed=4)


def test_every_prefix_of_the_order_is_class_balanced():
    stars = _stars(100, 100, 0)
    positives = set(stars.loc[stars["label"] == 1, "tid"])
    order = sample.download_order(stars)
    for length in (10, 40, 100, 150):
        n_pos = sum(tid in positives for tid in order[:length])
        assert abs(n_pos - (length - n_pos)) <= 1