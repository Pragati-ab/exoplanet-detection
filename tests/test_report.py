from transitlens.service.report import build_report

SCOPE = "Not the probability that a planet exists."


def job(**over):
    candidate = {
        "rank": 1, "period_d": 0.8472, "duration_h": 3.0, "depth_ppm": 3062.8, "snr": 38.9,
        "n_transits": 71, "probability": 0.02, "possible_alias_of": None, "alias_ratio": None,
        "reason": "", "vetting_summary": "6 of 10 checks passed.",
        "vetting": [{"name": "duration_plausibility", "status": "fail", "threshold": "ratio < 2",
                     "reason": "Too long <b>for a planet</b>."}],
        "explanation": {"typical_probability": 0.97, "effects": [
            {"label": "duration vs expectation", "value": 2.79, "typical": 0.78, "effect": -0.277},
            {"label": "star temperature", "value": None, "typical": 5780, "effect": 0.013}]},
    }
    report = {"n_sectors": 3, "n_cadences": 43415, "baseline_d": 762.0,
              "stellar": {"tmag": 12.6, "teff": 3471, "rad": 0.5},
              "candidates": [{**candidate, **over}], "notes": [SCOPE, "Only one sector <i>used</i>."]}
    return {"tic_id": 1133072, "report": report}


def test_the_report_has_the_scope_the_signals_the_checks_and_the_explanation():
    html = build_report(job(), SCOPE)
    assert "TIC 1133072" in html and SCOPE in html and "0.8472" in html and "2.0%" in html
    assert "duration plausibility" in html and "Fail" in html and "-27.7 points" in html
    assert "not measured" in html and "6 of 10 checks passed." in html
    assert html.count(SCOPE) == 1  # the scope note is not repeated under Notes


def test_text_from_the_pipeline_is_escaped():
    html = build_report(job(), SCOPE)
    assert "<b>for a planet</b>" not in html and "&lt;b&gt;for a planet&lt;/b&gt;" in html
    assert "<i>used</i>" not in html


def test_unscored_aliases_and_empty_searches_are_described():
    html = build_report(job(probability=None, possible_alias_of=2, alias_ratio=3.0), SCOPE)
    assert "not scored" in html and "alias of 2" in html
    empty = job()
    empty["report"]["candidates"] = []
    assert "No periodic signal" in build_report(empty, SCOPE)


def test_print_option_and_embedded_figure(tmp_path):
    figure = tmp_path / "f.png"
    figure.write_bytes(b"\x89PNG")
    html = build_report(job(), SCOPE, figure, print_now=True)
    assert "data:image/png;base64," in html and "print()" in html
    assert "print()" not in build_report(job(), SCOPE)
