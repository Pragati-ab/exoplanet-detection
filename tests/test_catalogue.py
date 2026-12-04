import json

import pandas as pd
import pytest

from transitlens.service.catalogue import Catalogue


def table():
    return pd.DataFrame({
        "tid": [101, 101, 222333444, 555, 666], "toi": [1.01, 1.02, 566.01, 7.01, 8.01],
        "tfopwg_disp": ["CP", "pc", "FP", "KP", "APC"],
        "pl_orbper": [3.5, 7.1, 0.8465, 12.0, None], "pl_trandep": [2000, 900, 3000, 400, None],
        "st_tmag": [9.0, 9.0, 12.6, 8.0, 14.0], "st_teff": [5700, 5700, 3471, 6000, None],
    })


@pytest.fixture
def catalogue():
    return Catalogue(table(), trained_tics={101, 222333444}, snapshot="toi_test.csv")


def test_summary_counts_by_category(catalogue):
    summary = catalogue.summary()
    assert {k: summary[k] for k in ("total", "snapshot", "known", "candidates",
                                    "false-positives", "trained_stars")} == {
        "total": 5, "snapshot": "toi_test.csv", "known": 2, "candidates": 2,
        "false-positives": 1, "trained_stars": 2}


def test_a_category_lists_its_dispositions_brightest_first(catalogue):
    out = catalogue.search("known")
    assert out["total"] == 2 and [i["toi"] for i in out["items"]] == ["7.01", "1.01"]
    assert [i["tmag"] for i in out["items"]] == [8.0, 9.0]


def test_items_carry_catalogue_values_and_the_training_flag(catalogue):
    item = catalogue.search("false-positives")["items"][0]
    assert item["tic"] == 222333444 and item["disposition"] == "FP" and item["toi"] == "566.01"
    assert item["period_d"] == 0.8465 and item["depth_ppm"] == 3000 and item["in_training"]
    assert catalogue.search("known")["items"][0]["in_training"] is False


def test_missing_values_and_missing_columns_become_none(catalogue):
    item = catalogue.search("candidates", "8.01")["items"][0]
    assert item["period_d"] is None and item["teff"] is None
    thin = Catalogue(table()[["tid", "toi", "tfopwg_disp"]])
    assert thin.search("known")["items"][0]["depth_ppm"] is None
    json.dumps(catalogue.search(), allow_nan=False)


@pytest.mark.parametrize("query, expected", [
    ("566.01", ["566.01"]), ("TOI-566.01", ["566.01"]), ("toi 1.0", ["1.01", "1.02"]),
    ("566", ["566.01"]), ("222333", ["566.01"]), ("TIC 222333444", ["566.01"]),
    ("TIC 101", ["1.01", "1.02"]), ("nonsense", [])])
def test_lookup_by_toi_or_tic(catalogue, query, expected):
    assert sorted(i["toi"] for i in catalogue.search(None, query)["items"]) == sorted(expected)


def test_paging_and_limits(catalogue):
    page = catalogue.search(None, "", limit=2, offset=2)
    assert page["total"] == 5 and page["offset"] == 2 and len(page["items"]) == 2


def test_an_unknown_category_and_a_table_without_the_needed_columns_are_refused(catalogue):
    with pytest.raises(ValueError):
        catalogue.search("planets")
    with pytest.raises(ValueError):
        Catalogue(pd.DataFrame({"tid": [1]}))


def test_from_directories_reads_the_newest_snapshot_and_the_trained_stars(tmp_path):
    external, processed = tmp_path / "ext", tmp_path / "proc"
    external.mkdir()
    processed.mkdir()
    table().iloc[:2].to_csv(external / "toi_2025-01-01.csv", index=False)
    table().to_csv(external / "toi_2026-01-01.csv", index=False)
    pd.DataFrame({"tid": [101, 555], "recovered": [True, False], "usable": [True, True]}).to_csv(
        processed / "blind_features.csv", index=False)
    cat = Catalogue.from_directories(external, processed)
    assert cat.snapshot == "toi_2026-01-01.csv" and cat.summary()["total"] == 5
    assert cat.trained == {101}
    assert Catalogue.from_directories(tmp_path / "none", processed) is None


def test_named_collections_use_only_catalogue_columns(catalogue):
    ids = {c["id"]: c["count"] for c in catalogue.summary()["collections"]}
    assert ids == {"faint": 2, "long": 0, "shallow": 1, "rejected": 1}
    assert [i["toi"] for i in catalogue.search(collection="faint")["items"]] == ["566.01", "8.01"]
    assert catalogue.search("known", collection="shallow")["items"][0]["toi"] == "7.01"
    with pytest.raises(ValueError):
        catalogue.search(collection="nope")
    thin = Catalogue(table()[["tid", "toi", "tfopwg_disp"]])
    assert [c["id"] for c in thin.summary()["collections"]] == ["rejected"]
    with pytest.raises(ValueError):
        thin.search(collection="faint")
