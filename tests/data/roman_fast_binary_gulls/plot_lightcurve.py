"""Plot the generated Roman photometry and its noiseless truth curve."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
LIGHT_CURVE = (
    ROOT
    / "roman_fast_binary_candidate"
    / "roman_fast_binary_candidate_0_0_9007.det.lc"
)
OUTPUT = ROOT / "roman_fast_binary_candidate_magnitude_lightcurve.png"

T0_JD = 2461662.0
BANDS = ("F146", "F087", "F213")
# GULLS observatory indices use F146, F087, F213 order for this simulation.
SOURCE_MAG = np.array([22.8908, 26.2683, 21.3381])


def _header_values(prefix: str) -> np.ndarray:
    with LIGHT_CURVE.open(encoding="ascii") as stream:
        line = next(line for line in stream if line.startswith(prefix))
    return np.asarray([float(value) for value in line.split(":", 1)[1].split()])


def main() -> None:
    data = np.loadtxt(LIGHT_CURVE, comments="#")
    source_fraction = _header_values("#fs:")
    baseline_mag = SOURCE_MAG + 2.5 * np.log10(source_fraction)

    figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for observatory, (axis, band) in enumerate(zip(axes, BANDS)):
        selected = data[:, 5].astype(int) == observatory
        rows = data[selected]
        rows = rows[np.argsort(rows[:, 10])]
        time = rows[:, 10] - T0_JD
        positive = rows[:, 1] > 0.0
        observed_mag = baseline_mag[observatory] - 2.5 * np.log10(rows[positive, 1])
        observed_err = (2.5 / np.log(10.0)) * rows[positive, 2] / rows[positive, 1]
        truth_mag = baseline_mag[observatory] - 2.5 * np.log10(rows[:, 3])

        axis.errorbar(
            time[positive],
            observed_mag,
            yerr=observed_err,
            fmt=".",
            color="0.55",
            alpha=0.35,
            markersize=2,
            elinewidth=0.35,
            label="simulated photometry",
        )
        axis.plot(time, truth_mag, color="tab:red", linewidth=1.4, label="truth")
        axis.set_ylabel(f"{band} mag")
        axis.invert_yaxis()
        axis.grid(alpha=0.18)

    axes[0].legend(loc="best", frameon=False)
    axes[-1].set_xlabel(r"JD $-$ 2461662 (day)")
    figure.suptitle(r"Roman binary lens: $s=1.22$, $q=10^{-3}$, $\alpha=10.5^\circ$")
    figure.tight_layout()
    figure.savefig(OUTPUT, dpi=180)


if __name__ == "__main__":
    main()
