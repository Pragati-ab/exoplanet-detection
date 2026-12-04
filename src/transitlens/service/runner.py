"""The real analysis the service runs: the saved model, the pipeline, a report and a figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # a server has no display

import pandas as pd

from transitlens import config
from transitlens.pipeline import analyse
from transitlens.search.plots import plot_result
from transitlens.service.payload import attach_payloads

# Measured on stars the final model never saw (results/final_blind): the hold-out ROC-AUC of the
# blind-mode model, and the share of catalogue signals the transit search recovers.
METRICS = {"blind_holdout_auc": 0.949, "bls_recovery": 0.80}
THRESHOLDS_FILE = config.PROJECT_ROOT / "results" / "final_blind" / "test_thresholds.csv"


def load_thresholds(path: Path = THRESHOLDS_FILE) -> list[dict] | None:
    """The hold-out threshold table, as rows, or None if it has not been produced."""
    if not Path(path).is_file():
        return None
    table = pd.read_csv(path)
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()}
            for row in table.to_dict("records")]


def make_runner(model_path: Path | str = analyse.DEFAULT_MODEL_PATH,
                out_dir: Path | None = None):
    """A function tic_id -> (report dict, figure path or None). The model is loaded once."""
    bundle = analyse.load_model(model_path)
    out = Path(out_dir) if out_dir else config.PROJECT_ROOT / "results" / "reports"
    out.mkdir(parents=True, exist_ok=True)

    def run(tic_id: int, progress=None):
        report, result, lc = analyse.analyse_star(tic_id, bundle=bundle, progress=progress)
        figure = None
        if result is not None:
            figure = out / f"tic{tic_id}.png"
            plot_result(result, lc.time, lc.flux, figure)
        return attach_payloads(report.to_dict(), lc.time, lc.flux, lc.sector), figure

    run.model_info = {  # type: ignore[attr-defined]
        "name": bundle.get("model_name"), "mode": bundle.get("mode"),
        "n_train": bundle.get("n_train"), "n_features": len(bundle.get("features", [])),
        "explained": bool(bundle.get("reference")), "note": bundle.get("note"),
        "metrics": METRICS, "thresholds": load_thresholds(),
    }
    return run
