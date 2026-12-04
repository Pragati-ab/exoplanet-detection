"""Analyse one TESS star from its TIC ID: download, search, measure, score.

Prints the strongest periodic signals with their measurements, a planet-likeness
probability and the vetting checks, and writes a JSON report and a figure to results/reports/.

Usage:
    python scripts/analyse_tic.py --tic 1133072
    python scripts/analyse_tic.py --tic 219338557 --max-sectors 2     # fewer downloads, faster
The probability says how much the signal resembles the TOI catalogue's planets rather than its
false positives. It is not the probability that a planet exists.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from transitlens import config
from transitlens.explain.occlusion import describe
from transitlens.pipeline import analyse
from transitlens.search.plots import plot_result

EVIDENCE = ["snr", "n_transits", "odd_even_sigma", "secondary_snr", "shape_ratio",
            "duration_ratio", "snr_null_z"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tic", type=int, required=True)
    parser.add_argument("--max-sectors", type=int, default=None)
    parser.add_argument("--model", default=str(analyse.DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    start = time.perf_counter()
    report, result, lc = analyse.analyse_star(
        args.tic, args.model, max_sectors=args.max_sectors)
    print(f"TIC {args.tic}: {report.n_sectors} sectors, {report.n_cadences} cadences, "
          f"baseline {report.baseline_d:.0f} d, {time.perf_counter() - start:.0f} s")
    print("stellar:", {k: round(v, 3) for k, v in report.stellar.items()} or "unavailable")

    rows = []
    for c in report.candidates:
        alias = f"#{c.possible_alias_of} (x{c.alias_ratio:.2f})" if c.possible_alias_of else ""
        rows.append({
            "rank": c.rank, "period_d": c.period_d, "duration_h": c.duration_h,
            "depth_ppm": c.depth_ppm, "snr": c.snr, "transits": c.n_transits,
            "probability": c.probability,
            "alias_of": alias,
        })
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        if rows:
            print("\nstrongest signals:")
            print(pd.DataFrame(rows).to_string(index=False))
            print("\nevidence behind each probability:")
            print(pd.DataFrame([{"rank": c.rank, **{k: c.features.get(k) for k in EVIDENCE}}
                                for c in report.candidates]).to_string(index=False))
    explained = [c for c in report.candidates if c.explanation]
    if explained:
        print("\nwhy this probability (effect of each measurement against a typical TOI signal):")
        for c in explained:
            print(f"\n  signal {c.rank}: {c.probability:.3f} "
                  f"(typical signal {c.explanation['typical_probability']:.3f})")
            for effect in c.explanation["effects"][:4]:
                print(f"    {describe(effect)}")
    if report.candidates:
        print("\nvetting (what each check found):")
        marks = {"pass": "PASS", "fail": "FAIL", "inconclusive": "????", "not_run": "----"}
        for c in report.candidates:
            print(f"\n  signal {c.rank}, P = {c.period_d:.4f} d: {c.vetting_summary}")
            for check in c.vetting:
                if check["status"] != "pass" or c.rank == 1:
                    print(f"    [{marks[check['status']]}] {check['name']}: {check['reason']}")
    for note in report.notes:
        print(f"\nnote: {note}")

    out = config.PROJECT_ROOT / "results" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"tic{args.tic}.json").write_text(
        json.dumps(report.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
    if result is not None:
        plot_result(result, lc.time, lc.flux, out / f"tic{args.tic}.png")
    print(f"\nWrote {out / f'tic{args.tic}.json'}" + (" and the figure" if result else ""))


if __name__ == "__main__":
    main()
