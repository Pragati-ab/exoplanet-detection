"""A printable report of one analysis, as one self-contained HTML page.

The browser's Save as PDF turns it into a PDF, so the server needs no PDF library. Every value
that came from a catalogue or a pipeline message is escaped before it is written.
"""
from __future__ import annotations

import base64
import math
from datetime import UTC, datetime
from html import escape
from pathlib import Path

STATUS = {"pass": "Pass", "fail": "Fail", "inconclusive": "Unsure", "not_run": "Not run"}
CSS = """
body{font:14px/1.5 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;color:#1b1f27;margin:0;
background:#fff}
main{max-width:860px;margin:0 auto;padding:32px 28px 56px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:30px 0 8px;border-bottom:1px solid #d5d9e2;
padding-bottom:4px}h3{font-size:14px;margin:18px 0 6px}
.sub,.small{color:#5d6675;font-size:12.5px}.note{border-left:4px solid #6b7cff;background:#f2f4ff;
padding:10px 14px;margin:16px 0;font-size:13px}
table{border-collapse:collapse;width:100%;margin:6px 0 10px;font-size:13px}
th,td{border-bottom:1px solid #e3e6ee;padding:5px 8px;text-align:left;vertical-align:top}
th{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#5d6675}
.s{font-weight:600;white-space:nowrap}.s.pass{color:#1f7a3d}.s.fail{color:#b3261e}
.s.inconclusive{color:#8a5a00}.s.not_run{color:#5d6675}
img{max-width:100%;border:1px solid #d5d9e2;border-radius:6px}
.bar{display:inline-block;height:9px;border-radius:2px;vertical-align:middle}
@media print{main{padding:0}h2{break-after:avoid}table,img{break-inside:avoid}}
"""


def _n(value, digits=2, unit="") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:,.{digits}f}{unit}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    cells = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def _signal(candidate: dict) -> str:
    probability = candidate.get("probability")
    score = "not scored" if probability is None else f"{100 * probability:.1f}%"
    alias = ""
    if candidate.get("possible_alias_of"):
        alias = (f" (possible alias of signal {candidate['possible_alias_of']}, "
                 f"x{_n(candidate.get('alias_ratio'))})")
    period = _n(candidate["period_d"], 4)
    out = [(f"<h3>Signal {candidate['rank']}: period {period} d{escape(alias)}"
            f" - planet-likeness {score}</h3>")]
    if candidate.get("reason"):
        out.append(f"<p class='small'>{escape(str(candidate['reason']))}</p>")
    if candidate.get("vetting_summary"):
        out.append(f"<p>{escape(candidate['vetting_summary'])}</p>")
    checks = [[(f"<span class='s {escape(c['status'])}'>"
                f"{escape(STATUS.get(c['status'], c['status']))}</span>"),
               escape(c["name"].replace("_", " ")), escape(c.get("reason") or ""),
               escape(c.get("threshold") or "")] for c in candidate.get("vetting", [])]
    if checks:
        out.append(_table(["Status", "Check", "Finding", "Rule"], checks))
    effects = (candidate.get("explanation") or {}).get("effects") or []
    if effects:
        top = max(abs(e["effect"]) for e in effects) or 1.0
        rows = []
        for e in effects:
            width = round(90 * abs(e["effect"]) / top)
            colour = "#1f7a3d" if e["effect"] > 0 else "#b3261e"
            value = "not measured" if e.get("value") is None else _n(e["value"], 3)
            bar = f"<span class='bar' style='width:{width}px;background:{colour}'></span>"
            rows.append([escape(e["label"]), value, _n(e["typical"], 3),
                         f"{bar} {e['effect'] * 100:+.1f} points"])
        typical = _n(100 * (candidate["explanation"].get("typical_probability") or 0), 1)
        out.append("<p class='small'>Effect of each measurement on the probability, against a "
                    f"typical catalogue signal (which scores {typical}%). An approximation: the "
                    "features interact.</p>")
        out.append(_table(["Measurement", "This signal", "Typical", "Effect"], rows))
    return "".join(out)


def build_report(job: dict, scope: str, figure: Path | None = None,
                 print_now: bool = False) -> str:
    """The report for a finished job (``job`` is Job.to_dict() with its report)."""
    report = job["report"]
    stellar = report.get("stellar") or {}
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    star = _table(["Sectors", "Cadences", "Baseline", "Tmag", "Teff", "Radius"], [[
        str(report["n_sectors"]), _n(report["n_cadences"], 0), _n(report["baseline_d"], 0, " d"),
        _n(stellar.get("tmag")), _n(stellar.get("teff"), 0, " K"), _n(stellar.get("rad"), 2, " R☉")]])
    rows = [[str(c["rank"]), _n(c["period_d"], 4), _n(c["duration_h"]), _n(c["depth_ppm"], 0),
             _n(c["snr"], 1), _n(c["n_transits"], 0),
             "not scored" if c.get("probability") is None else f"{100 * c['probability']:.1f}%",
             ("alias of " + str(c["possible_alias_of"])) if c.get("possible_alias_of") else ""]
            for c in report["candidates"]]
    summary = (_table(["#", "Period (d)", "Duration (h)", "Depth (ppm)", "SNR", "Transits",
                       "Planet-likeness", "Note"], rows) if rows
               else "<p>No periodic signal with at least two transits was found.</p>")
    picture = ""
    if figure is not None and Path(figure).is_file():
        data = base64.b64encode(Path(figure).read_bytes()).decode("ascii")
        picture = f"<h2>Search</h2><img alt='Search result' src='data:image/png;base64,{data}'>"
    notes = "".join(f"<li>{escape(str(n))}</li>" for n in report.get("notes", []) if n != scope)
    printer = "<script>addEventListener('load',()=>print())</script>" if print_now else ""
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>TransitLens report - TIC {int(job['tic_id'])}</title><style>{CSS}</style></head>"
            f"<body><main><h1>TransitLens analysis report</h1>"
            f"<p class='sub'>TIC {int(job['tic_id'])} - generated {now} - TESS SPOC 2-minute data</p>"
            f"<div class='note'>{escape(scope)}</div><h2>Star and data</h2>{star}"
            f"<h2>Signals found by the search (strongest first)</h2>{summary}{picture}"
            f"<h2>Evidence per signal</h2>{''.join(_signal(c) for c in report['candidates'])}"
            f"{'<h2>Notes</h2><ul>' + notes + '</ul>' if notes else ''}</main>{printer}</body></html>")
