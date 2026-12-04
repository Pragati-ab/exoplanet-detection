"""Print test stars the model did not train on: 5 known planets and 5 known false positives.

    python scripts/pick_test_stars.py

Uses your own TOI table and the model's training list, so the labels are the catalogue's
and every star is outside the training sample. Bright stars with periods of 1-15 days come first
(they have the cleanest light curves)."""
from transitlens import config
from transitlens.service.catalogue import Catalogue

cat = Catalogue.from_directories(config.EXTERNAL_DIR, config.PROCESSED_DIR)
if cat is None:
    raise SystemExit("No data/external/toi_*.csv found.")


def pick(codes, n):
    out, seen = [], set()
    t = cat.table
    t = t[t["tfopwg_disp"].isin(codes) & ~t["tid"].astype("int64").isin(cat.trained)]
    for col in ("st_tmag",):
        if col in t.columns:
            t = t[t[col] < 12].sort_values(col)
    if "pl_orbper" in t.columns:
        t = t[t["pl_orbper"].between(1, 15)]
    for _, r in t.iterrows():
        tic = int(r["tid"])
        if tic not in seen:
            seen.add(tic)
            out.append(r)
        if len(out) == n:
            break
    return out


for title, codes in (("KNOWN PLANETS (expect a high score)", ("CP", "KP")),
                     ("FALSE POSITIVES (expect a low score)", ("FP", "FA"))):
    print(f"\n{title}")
    for r in pick(codes, 5):
        print(f"  TIC {int(r['tid']):<11} TOI-{r['toi']:<8.2f} {r['tfopwg_disp']}  "
              f"P={r.get('pl_orbper', float('nan')):.3f} d  Tmag={r.get('st_tmag', float('nan')):.1f}")
