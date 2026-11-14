import pandas as pd
import pytest

from transitlens.data import toi
from transitlens.data.resolve import parse_identifier


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TIC 261136679", ("tic", "261136679")),
        ("tic261136679", ("tic", "261136679")),
        ("TIC-261136679", ("tic", "261136679")),
        ("TOI-700.01", ("toi", "700")),
        ("toi 700", ("toi", "700")),
        ("WASP-18", ("name", "WASP-18")),
        ("  Pi Mensae ", ("name", "Pi Mensae")),
    ],
)
def test_parse_identifier(text, expected):
    assert parse_identifier(text) == expected


def test_bare_number_is_rejected_as_ambiguous():
    with pytest.raises(ValueError, match="ambiguous"):
        parse_identifier("261136679")


@pytest.fixture
def fake_toi():
    df = pd.DataFrame(
        {
            "toi": [700.01, 700.02, 101.01, 5.01],
            "toipfx": [700, 700, 101, 5],
            "tid": [111, 111, 222, 333],
            "tfopwg_disp": ["CP", "PC", None, "FP"],
            "pl_orbper": [37.4, 16.1, 1.5, 2.0],
            "pl_trandep": [1000.0, 800.0, 500.0, 300.0],
            "pl_trandurh": [3.0, 2.5, 1.0, 1.2],
            "st_tmag": [10.0, 10.0, 9.0, 11.0],
        }
    )
    df.attrs["snapshot"] = "fake.csv"
    return df


def test_tic_for_toi_accepts_integer_or_decimal(fake_toi):
    assert toi.tic_for_toi(fake_toi, 700) == 111
    assert toi.tic_for_toi(fake_toi, "700.02") == 111


def test_tic_for_unknown_toi_raises(fake_toi):
    with pytest.raises(KeyError):
        toi.tic_for_toi(fake_toi, 9999)


def test_tois_for_tic_returns_all_candidates(fake_toi):
    assert list(toi.tois_for_tic(fake_toi, 111)["toi"]) == [700.01, 700.02]
    assert toi.tois_for_tic(fake_toi, 999).empty