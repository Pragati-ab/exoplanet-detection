"""How do the vetting checks behave on signals whose labels we know? (development stars only)

For every check, this prints how many known planets (CP/KP) and known false positives (FP/FA)
pass, fail or are inconclusive. The number that matters most is the planet fail rate: a check
that fails many real planets is too strict. The false-positive fail rate says how much it
catches. Thresholds live in transitlens/vetting/checks.py (Thresholds); if you change them,
change them for a reason you can state, then re-run this. The hold-out stars are not used.

Usage:  python scripts/calibrate_vetting.py
"""
from __future__ import annotations

import pandas as pd

from transitlens import config
from transitlens.vetting import checks

BLIND = "blind_features.csv"


def label_group(df: pd.DataFrame) -> pd.Series:
    return df["label"].map({1: "planet (CP/KP)", 0: "false positive (FP/FA)"})


def run_checks(df: pd.DataFrame, t: checks.Thresholds = checks.DEFAULT) -> pd.DataFrame:
    """One row per (signal, check) with the status. Alias checks use the BLS SNR at P/2."""
    rows = []
    for record in df.to_dict("records"):
        results = checks.vet_features(record, alias_half=record.get("bls_alias_half"), t=t)
        for c in results:
            rows.append({"toi": record["toi"], "tid": record["tid"], "label": record["label"],
                         "tfopwg_disp": record["tfopwg_disp"], "check": c.name, "status": c.status})
    return pd.DataFrame(rows)


def summary(long: pd.DataFrame) -> pd.DataFrame:
    long = long.assign(group=label_group(long))
    table = (long.groupby(["check", "group"])["status"].value_counts(normalize=True)
             .unstack(fill_value=0.0).reindex(columns=["pass", "inconclusive", "fail"],
                                              fill_value=0.0))
    return table.reset_index()


def per_signal(long: pd.DataFrame) -> pd.DataFrame:
    """How many signals have at least one failed check, by label."""
    flagged = long.assign(failed=long["status"].eq("fail"))
    per = flagged.groupby(["toi", "tid", "label"])["failed"].sum().reset_index()
    per["group"] = label_group(per)
    return per.groupby("group")["failed"].agg(
        signals="size", any_fail=lambda s: float((s > 0).mean()),
        mean_fails="mean", two_or_more=lambda s: float((s >= 2).mean())).reset_index()


def diagnostics(df: pd.DataFrame) -> None:
    """Where would a threshold have to sit? Quantiles of the quantities behind the two checks
    that fail the most real planets (odd/even and period alias)."""
    group = label_group(df)
    if "odd_even_sigma" in df:
        print("\n=== abs(odd/even sigma): quantiles by group ===")
        q = df["odd_even_sigma"].abs().groupby(group).quantile([0.5, 0.8, 0.9, 0.95, 0.98, 0.99])
        print(q.unstack().round(2).to_string())
    if {"odd_even_sigma", "snr"} <= set(df.columns):
        frac = 2 * df["odd_even_sigma"].abs() / df["snr"]
        print("\n=== estimated odd/even depth difference (fraction of depth) ===")
        print(frac.groupby(group).quantile([0.5, 0.8, 0.9, 0.95, 0.98]).unstack().round(2)
              .to_string())
    if "bls_alias_half" in df:
        print("\n=== BLS SNR at P/2 relative to the peak: quantiles by group ===")
        q = df["bls_alias_half"].groupby(group).quantile([0.5, 0.8, 0.9, 0.95, 0.98, 0.99])
        print(q.unstack().round(2).to_string())
    for col in ("possible_alias_of", "match_relation"):
        if col in df:
            print(f"\n=== {col}: share of each group ===")
            print(pd.crosstab(df[col].fillna("none"), group, normalize="columns").round(3))


def main() -> None:
    pd.set_option("display.width", 200)
    raw = pd.read_csv(config.PROCESSED_DIR / BLIND)
    split = pd.read_csv(config.PROCESSED_DIR / "split.csv")
    dev = set(split.loc[split["split"] == "dev", "tid"])
    df = raw[raw["recovered"].eq(True) & raw["usable"].eq(True) & raw["tid"].isin(dev)]
    print(f"{len(df)} recovered dev signals "
          f"({int(df['label'].sum())} planets / {int((1 - df['label']).sum())} false positives)")
    long = run_checks(df)
    out = config.PROJECT_ROOT / "results" / "vetting"
    out.mkdir(parents=True, exist_ok=True)
    table = summary(long)
    table.to_csv(out / "check_status_by_label.csv", index=False)
    print("\n=== share of signals passing / inconclusive / failing each check ===")
    print(table.round(3).to_string(index=False))
    overall = per_signal(long)
    overall.to_csv(out / "failed_checks_per_signal.csv", index=False)
    print("\n=== failed checks per signal ===")
    print(overall.round(3).to_string(index=False))
    diagnostics(df)
    print("\nWritten to results/vetting/")


if __name__ == "__main__":
    main()