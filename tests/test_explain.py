import numpy as np
import pandas as pd
import pytest

from transitlens.explain import occlusion

REFERENCE = {"snr": 10.0, "depth_ppm": 1000.0, "tmag": 12.0}


def score(frame):
    # probability rises with SNR, falls with depth, ignores tmag
    z = 0.2 * (frame["snr"].to_numpy() - 10.0) - 0.001 * (frame["depth_ppm"].to_numpy() - 1000.0)
    return 1.0 / (1.0 + np.exp(-z))


ROW = pd.DataFrame({"snr": [30.0], "depth_ppm": [3000.0], "tmag": [14.0], "extra": [1.0]})


def test_effects_have_the_right_sign_and_the_unused_feature_has_none():
    out = occlusion.explain_row(score, ROW, ["snr", "depth_ppm", "tmag"], REFERENCE, top=3)
    by = {e["feature"]: e["effect"] for e in out["effects"]}
    assert by["snr"] > 0 and by["depth_ppm"] < 0 and by["tmag"] == pytest.approx(0.0)
    assert out["probability"] == pytest.approx(float(score(ROW)[0]))
    assert out["typical_probability"] == pytest.approx(0.5)


def test_effects_are_sorted_by_size_and_truncated():
    out = occlusion.explain_row(score, ROW, ["snr", "depth_ppm", "tmag"], REFERENCE, top=2)
    sizes = [abs(e["effect"]) for e in out["effects"]]
    assert len(sizes) == 2 and sizes == sorted(sizes, reverse=True)
    assert out["effects"][-1]["feature"] != "tmag"


def test_a_two_column_predict_proba_is_accepted():
    out = occlusion.explain_row(lambda f: np.column_stack([1 - score(f), score(f)]), ROW,
                                ["snr"], REFERENCE)
    assert out["effects"][0]["effect"] > 0


def test_missing_values_are_reported_as_none_and_json_safe():
    row = ROW.assign(snr=np.nan)
    out = occlusion.explain_row(lambda f: np.full(len(f), 0.3), row, ["snr"], REFERENCE)
    assert out["effects"][0]["value"] is None
    assert "not measured" in occlusion.describe(out["effects"][0])


def test_features_without_a_reference_are_skipped_and_one_row_is_required():
    out = occlusion.explain_row(score, ROW, ["snr", "extra"], REFERENCE)
    assert [e["feature"] for e in out["effects"]] == ["snr"]
    with pytest.raises(ValueError):
        occlusion.explain_row(score, pd.concat([ROW, ROW]), ["snr"], REFERENCE)


def test_describe_is_plain_language():
    text = occlusion.describe({"label": "transit signal-to-noise", "value": 30.0,
                               "typical": 10.0, "effect": 0.12})
    assert text == "transit signal-to-noise (30; typical 10) raises the probability by 12.0 points"
