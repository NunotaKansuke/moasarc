"""Replace GULLS's direct-event signal with canonical VBM Kepler truth.

GULLS owns cadence, blends, detector errors, and the seeded noise draw.  VBM
owns the annual+Roman parallax, physical Kepler state, and band-dependent
finite-source limb-darkened magnification.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import numpy as np
import VBMicrolensing

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc"
EPHEMERIS = ROOT.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv"
T0 = 11662.0
TE = 26.281932660122358
U0 = 0.032
ALPHA = 0.0
RHO = 0.0025172342073055266
Q = 0.001
S = 0.92
W1, W2, W3 = (0.0008552852343204201, 0.0035440382604752696, -0.0007482284885105656)
SZS, AR = 0.358884285686, 0.978309581698
PIEN, PIEE = 0.07352542622068402, -0.049016950813789345
# Conventional linear coefficients, interpolated for the selected catalogue
# atmosphere (Teff=5838 K, logg=4.05, [Fe/H]=0) in F146/F087/F213 order.
LIMB_DARKENING = np.array([0.358, 0.486, 0.273])

def header_and_data(path: Path):
    header = [line for line in path.read_text(encoding="ascii").splitlines(True) if line.startswith("#")]
    return header, np.loadtxt(path, comments="#")

def source_fractions(header):
    line = next(line for line in header if line.startswith("#fs:"))
    return np.asarray([float(x) for x in line.split(":", 1)[1].split()])

def magnification(data):
    eph = np.loadtxt(EPHEMERIS, delimiter=",", comments="#")
    with tempfile.TemporaryDirectory(prefix="roman-caustic-vbm-") as temporary:
        root = Path(temporary); satellites = root / "satellites"; satellites.mkdir()
        # Catalogue star 1225: RA=267.34689 deg, Dec=-29.910865 deg.
        (root / "event.coordinates").write_text("17:49:23.2536 -29:54:39.114\n", encoding="ascii")
        rows = ["$$SOE", *(" ".join(map(str, row)) + " 0.0" for row in eph), "$$EOE"]
        (satellites / "satellite1.txt").write_text("\n".join(rows) + "\n", encoding="ascii")
        # The caustic peak is substantially sharper than the previous fast
        # fixture.  Generate the stored truth one decade tighter than the
        # fitting default so repeated VBM evaluations are numerically stable
        # relative to the Roman uncertainty at peak.
        vbm = VBMicrolensing.VBMicrolensing(); vbm.Tol = 1.e-6
        vbm.SetObjectCoordinates(str(root / "event.coordinates"), str(satellites))
        vbm.parallaxsystem = 1; vbm.t0_par_fixed = 1; vbm.t0_par = T0; vbm.satellite = 1
        parameters = [math.log(S), math.log(Q), U0, ALPHA, math.log(RHO), math.log(TE), T0, PIEN, PIEE, W1, W2, W3, SZS, AR]
        _, x, y, separation = vbm.BinaryLightCurveKepler(parameters, (data[:, 10] - 2450000.0).tolist())
        values = np.empty(len(data))
        for index, (sep, xx, yy, band) in enumerate(zip(separation, x, y, data[:, 5].astype(int))):
            vbm.a1 = float(LIMB_DARKENING[band])
            values[index] = vbm.BinaryMagDark(float(sep), Q, float(xx), float(yy), RHO, vbm.Tol)
    return values

def main():
    header, data = header_and_data(INPUT)
    fractions = source_fractions(header); bands = data[:, 5].astype(int)
    noise = data[:, 1] - data[:, 3]
    true = fractions[bands] * magnification(data) + (1.0 - fractions[bands])
    data[:, 3] = true; data[:, 1] = true + noise
    with INPUT.with_suffix(".tmp").open("w", encoding="ascii") as stream:
        stream.writelines(header); np.savetxt(stream, data, fmt="%.12g")
    INPUT.with_suffix(".tmp").replace(INPUT)

if __name__ == "__main__":
    main()
