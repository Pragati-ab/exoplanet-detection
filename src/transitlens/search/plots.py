"""One figure for a BLS result: the periodogram with its aliases, and the folded light curve."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transitlens.search.bls import ALIAS_RATIOS, BlsResult


def plot_result(result: BlsResult, time: np.ndarray, flux: np.ndarray, path: Path | str) -> None:
    """Left: SNR against period (log axis), best period and its aliases marked.
    Right: the light curve folded on the best period, with 30-minute bin means."""
    best = result.best
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    left.plot(result.periods, np.where(np.isfinite(result.snr), result.snr, np.nan),
              lw=0.7, color="0.3")
    left.set_xscale("log")
    left.set_xlabel("trial period (days)")
    left.set_ylabel("BLS signal-to-noise")
    if best is not None:
        left.axvline(best.period, color="C3", lw=1.2, label=f"best {best.period:.4f} d")
        for ratio in ALIAS_RATIOS:
            left.axvline(ratio * best.period, color="C0", lw=0.7, ls=":")
        left.legend(loc="upper right")
        phase = (time - best.epoch + 0.5 * best.period) % best.period - 0.5 * best.period
        hours = 24.0 * phase
        right.plot(hours, flux, ".", ms=1.5, color="0.7", rasterized=True)
        edges = np.arange(hours.min(), hours.max() + 0.5, 0.5)
        index = np.digitize(hours, edges)
        centres = [hours[index == i].mean() for i in np.unique(index)]
        means = [flux[index == i].mean() for i in np.unique(index)]
        right.plot(centres, means, "-o", ms=3, color="C3")
        span = max(4.0 * best.duration_h, 6.0)
        right.set_xlim(-span, span)
        right.set_title(f"folded: depth {best.depth_ppm:.0f} ppm, "
                        f"duration {best.duration_h:.1f} h, {best.n_transits} transits")
    right.set_xlabel("hours from mid-transit")
    right.set_ylabel("relative flux")
    fig.savefig(path, dpi=130)
    plt.close(fig)
