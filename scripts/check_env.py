"""Environment sanity check. Run: python scripts/check_env.py"""
import sys
from importlib.metadata import version
from importlib.util import find_spec

import numpy as np
from astropy.timeseries import BoxLeastSquares

PACKAGES = ["numpy", "scipy", "pandas", "matplotlib", "astropy",
            "astroquery", "lightkurve", "scikit-learn"]


def main() -> None:
    print(f"Python {sys.version.split()[0]}")
    for pkg in PACKAGES:
        print(f"{pkg:14s} {version(pkg)}")

    # Confirms the editable install of our own package is importable.
    assert find_spec("transitlens") is not None, "transitlens is not installed"
    print("transitlens import OK")

    # Synthetic transit: 3.0 d period, 0.2 d duration, 1% depth.
    t = np.linspace(0, 10, 500)
    y = np.ones_like(t)
    y[(t % 3.0) < 0.2] -= 0.01
    periods = np.linspace(2, 4, 200)
    result = BoxLeastSquares(t, y).power(periods, 0.2)
    best = result.period[result.power.argmax()]
    print(f"BLS smoke test: best period = {best:.2f} d (expected ~3.00)")


if __name__ == "__main__":
    main()