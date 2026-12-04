"""How well does blind mode (BLS ephemeris, no catalogue period) work? Development stars only.

Part 1, recovery: how often BLS finds the catalogue period, by label, brightness and period.
Part 2, classification: on the signals BLS recovered, the SAME cross-validation folds score
    catalogue_all   the 22 features measured at the catalogue ephemeris (the existing model)
    blind_all       the same 22 features measured at the BLS ephemeris
    blind_all+bls   blind_all plus the 8 BLS descriptors (SNR, SDE, alias ratios)
Because the rows and folds are identical, the three are directly comparable.

Needs features.csv, blind_features.csv (scripts/run_blind.py) and split.csv. The hold-out stars
are not used. Usage:  python scripts/compare_blind.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from transitlens import config
from transitlens.models import evaluate
from transitlens.search.blind import BLS_FEATURES

MODELS = ["hgb", "rf"]
BASE = evaluate.FEATURE_SETS["all"]


def recovery_tables(blind: pd.DataFrame, cat: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Recovery of every catalogue signal in ``blind``, split several ways."""
    extra = cat[["toi", "tid", "tmag", "n_sectors"]]
    # blind rows carry their own tmag/n_sectors only when recovered; use the catalogue's for all
    df = blind.drop(columns=["tmag", "n_sectors"], errors="ignore").merge(
        extra, on=["toi", "tid"], how="left")
    df["recovered"] = df["recovered"].fillna(False).astype(bool)
    df["same"] = df["recovered"] & (df["match_relation"] == "same")
    df["exact"] = df["same"] & (df["period_error_rel"].abs() < 1e-3)

    def table(by: pd.Series, name: str) -> pd.DataFrame:
        grouped = df.groupby(by, observed=True)
        out = grouped.agg(n=("recovered", "size"), found=("recovered", "mean"),
                          same_period=("same", "mean"), within_0p1pct=("exact", "mean"))
        out.index.name = name
        return out.reset_index()

    tmag = pd.cut(df["tmag"], [0, 10, 11, 12, 13, 30])
    period = pd.cut(df["catalogue_period"], [0, 1, 3, 10, 30, 1000])
    sectors = pd.cut(df["n_sectors"], [0, 1, 2, 4, 100])
    summary = pd.DataFrame({
        "signals": [len(df)], "recovered": [int(df["recovered"].sum())],
        "same_period": [int(df["same"].sum())], "within_0.1pct": [int(df["exact"].sum())],
    })
    relation = (df.loc[df["recovered"], "match_relation"].value_counts()
                .rename_axis("relation").reset_index(name="n"))
    return {
        "recovery_summary": summary, "recovery_by_relation": relation,
        "recovery_by_label": table(df["label"], "label"),
        "recovery_by_tmag": table(tmag, "tmag"),
        "recovery_by_period": table(period, "catalogue_period_d"),
        "recovery_by_sectors": table(sectors, "n_sectors"),
    }


def classification_table(cat: pd.DataFrame, blind: pd.DataFrame) -> pd.DataFrame:
    """Catalogue and blind features side by side, one row per recovered, usable signal."""
    got = blind[blind["recovered"].eq(True)
                & blind["usable"].eq(True)]
    keep = ["toi", "tid", "match_relation", "period_error_rel", *BASE, *BLS_FEATURES]
    renamed = got[keep].rename(columns={c: f"b_{c}" for c in BASE})
    return evaluate.prepare(cat).merge(
        renamed, on=["toi", "tid"], how="inner", validate="one_to_one")


def compare(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    blind_cols = [f"b_{c}" for c in BASE]
    sets = {"catalogue_all": BASE, "blind_all": blind_cols,
            "blind_all+bls": blind_cols + BLS_FEATURES}
    metrics, oof = evaluate.cross_validate(df, sets, MODELS)
    summary = evaluate.summarize(metrics, oof)

    rows = []
    relation = df["match_relation"].to_numpy()
    for (model, name), part in oof.groupby(["model", "feature_set"]):
        y, p = part["label"].to_numpy(), part["p"].to_numpy()
        positives = np.sort(p[y == 1])
        threshold = positives[int(np.floor(0.10 * len(positives)))]
        row = {"model": model, "feature_set": name,
               "far_at_90pct_recall": float((p[y == 0] >= threshold).mean())}
        for label, mask in (("same", relation == "same"), ("harmonic", relation != "same")):
            if mask.sum() > 20 and len(set(y[mask])) == 2:
                row[f"auc_{label}"] = float(evaluate.roc_auc_score(y[mask], p[mask]))
                row[f"n_{label}"] = int(mask.sum())
        rows.append(row)
    return {"classification": summary, "operating_and_by_relation": pd.DataFrame(rows)}


def main() -> None:
    pd.set_option("display.width", 220)
    cat = pd.read_csv(config.PROCESSED_DIR / "features.csv")
    blind = pd.read_csv(config.PROCESSED_DIR / "blind_features.csv")
    split = pd.read_csv(config.PROCESSED_DIR / "split.csv")
    dev_tids = set(split.loc[split["split"] == "dev", "tid"])
    cat, blind = cat[cat["tid"].isin(dev_tids)], blind[blind["tid"].isin(dev_tids)]
    print(f"development stars only: {cat['tid'].nunique()} stars")

    out_dir = config.PROJECT_ROOT / "results" / "blind"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = recovery_tables(blind, cat)
    df = classification_table(cat, blind)
    print(f"\nclassification set: {len(df)} recovered, usable signals "
          f"({int(df['label'].sum())} positive / {int((1 - df['label']).sum())} negative)")
    tables.update(compare(df))
    for name, table in tables.items():
        table.to_csv(out_dir / f"blind_{name}.csv", index=False)
        print(f"\n=== {name} ===")
        print(table.round(4).to_string(index=False))
    print("\nWritten to results/blind/")


if __name__ == "__main__":
    main()
