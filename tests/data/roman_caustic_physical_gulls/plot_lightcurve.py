"""Plot simulated Roman magnitudes and the injected VBM truth."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
LIGHT_CURVE = ROOT / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc"
SOURCE_MAG = np.array([18.9459, 21.9774, 17.6647])
BANDS = ("F146", "F087", "F213")
T0_JD = 2461662.0

def main():
    data = np.loadtxt(LIGHT_CURVE, comments="#")
    header = LIGHT_CURVE.read_text(encoding="ascii").splitlines()
    fs = np.asarray([float(x) for x in next(x for x in header if x.startswith("#fs:")).split(":", 1)[1].split()])
    base = SOURCE_MAG + 2.5 * np.log10(fs)
    figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for band, name, axis in zip(range(3), BANDS, axes):
        rows = data[data[:, 5].astype(int) == band]; rows = rows[np.argsort(rows[:, 10])]
        time = rows[:, 10] - T0_JD; positive = rows[:, 1] > 0
        axis.errorbar(time[positive], base[band] - 2.5*np.log10(rows[positive,1]), yerr=1.0857362*rows[positive,2]/rows[positive,1], fmt=".", color="0.55", alpha=.3, ms=2, elinewidth=.3)
        axis.plot(time, base[band] - 2.5*np.log10(rows[:,3]), color="tab:red", lw=1.3)
        axis.set_ylabel(f"{name} mag"); axis.invert_yaxis(); axis.grid(alpha=.18)
    axes[-1].set_xlabel("JD - 2461662 (day)")
    figure.suptitle(r"Roman physical caustic event: $M=0.5M_\odot$, $D_S=8.15$ kpc, $\mu=5$ mas yr$^{-1}$")
    figure.tight_layout(); figure.savefig(ROOT / "roman_caustic_physical_magnitude_lightcurve.png", dpi=180)

    # The close-planet caustic lies several days after t0, so retain a
    # dedicated diagnostic rather than hiding it in the full-season scale.
    rows = data[data[:, 5].astype(int) == 0]
    rows = rows[np.argsort(rows[:, 10])]
    time = rows[:, 10] - T0_JD
    selected = (time > 2.5) & (time < 6.5) & (rows[:, 1] > 0)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.errorbar(time[selected], base[0] - 2.5*np.log10(rows[selected, 1]), yerr=1.0857362*rows[selected, 2]/rows[selected, 1], fmt=".", color="0.55", alpha=.5, ms=3, elinewidth=.45, label="Roman F146 photometry")
    axis.plot(time[selected], base[0] - 2.5*np.log10(rows[selected, 3]), color="tab:red", lw=1.6, label="VBM truth")
    axis.set(xlabel="JD - 2461662 (day)", ylabel="F146 mag", title="Close-planet planetary-caustic crossing")
    axis.invert_yaxis(); axis.grid(alpha=.18); axis.legend(frameon=False)
    figure.tight_layout(); figure.savefig(ROOT / "roman_caustic_physical_planetary_caustic_zoom.png", dpi=180)

if __name__ == "__main__": main()
