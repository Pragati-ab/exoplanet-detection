import math

import numpy as np

from transitlens.data.tic import parse_tic_row


def test_parses_a_complete_row():
    row = {"Tmag": 10.2, "Teff": 5600.0, "logg": 4.4, "rad": 0.95, "ID": 123}
    assert parse_tic_row(row) == {"tmag": 10.2, "teff": 5600.0, "logg": 4.4, "rad": 0.95}


def test_masked_none_nan_and_missing_values_become_nan():
    row = {"Tmag": 10.0, "Teff": np.ma.masked, "logg": None, "rad": float("inf")}
    parsed = parse_tic_row(row)
    assert parsed["tmag"] == 10.0
    assert all(math.isnan(parsed[k]) for k in ("teff", "logg", "rad"))
    assert all(math.isnan(v) for v in parse_tic_row({}).values())
