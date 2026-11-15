# TransitLens dataset

## Sources
- TESS SPOC 2-minute light curves (PDCSAP_FLUX), retrieved from MAST in November 2026.
- TOI catalogue: NASA Exoplanet Archive snapshot `toi_2026-11-14.csv`
  - 8,175 rows
  - SHA-256: C8E6455E6694AF2F8E38A969DBAA56F93BA97F5D5976606CE4C4E780DFF62002
- Sample file: `sample_2026-11-14.csv`
  - SHA-256: 7DBAE8545FE93FDA43BDD7595E94D6A1ACD9E6309DD60C152DFB4CF67765CAE8

## Labels
- Positive: CP (821), KP (609). Negative: FP (1,319), FA (98).
- Excluded as unresolved: PC (4,832), APC (494), 2 unlabelled.

## Sample construction
- 2,847 labelled -> 2,815 with a usable period, epoch and duration.
- 2,516 signals (2,367 stars) have SPOC 2-minute light curves on MAST.
- At most 3 sectors per star, spread evenly across the available sectors.
- 2,513 signals from 2,364 stars reached feature extraction.
  - 2 stars failed preprocessing (non-positive PDCSAP flux in one sector each).
  - 1 further star was not downloaded: [confirm from download_failures.csv].
- 2,485 signals are usable (1,379 positive, 1,106 negative; 2,342 stars).
  - 26 had no transit in the downloaded sectors.
  - 2 had a duration above a quarter of the period.

## Split
- `data/processed/split.csv`: one hold-out split by star, stratified by label (seed 42).
- Development: 1,989 signals, 1,874 stars. Hold-out test: 496 signals, 468 stars.

## Software
Python 3.11.1. Exact versions: `requirements-lock.txt`
(numpy, scipy, pandas, matplotlib, astropy, astroquery, lightkurve, scikit-learn 1.9.1).

## Files
- `data/processed/features.csv`: one row per signal (features, label, diagnostics).
- `results/final/`: hold-out metrics, predictions, figures, error tables.
- `results/transitlens_model.joblib`: final model, refit on all labelled signals
  (no separate test score).
- Raw light curves are not in Git. Regenerate with `scripts/download_batch.py`
  (`--max-sectors 3`), then verify with `scripts/verify_raw.py`.

## Known issues
- TOI 1070.01: CROWDSAP = 0.01 gives an impossible depth above 100%. Kept in the data.
- Six of 115 files from the first trial download were truncated and re-downloaded;
  all raw files are now checked for completeness before use.