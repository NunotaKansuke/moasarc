"""Replace the GULLS direct-event magnification with canonical VBM truth.

GULLS still supplies the Roman cadence, detector errors, blending, and random
noise realization.  VBMicrolensing supplies the annual+satellite parallax,
Kepler trajectory, and band-specific limb-darkened finite-source
magnification.  Times passed to VBM are JD - 2450000; its satellite table is
full JD, exactly as required by the VBM API.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import numpy as np
import VBBinaryLensing


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "roman_fast_binary_candidate/roman_fast_binary_candidate_0_0_9007.det.lc"
EPHEMERIS = ROOT.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv"

T0 = 11662.0
TE = 30.0
U0 = 0.03
ALPHA = math.radians(10.5)
RHO = 0.0018
Q = 0.001
S = 1.22
W1 = 0.000007030743672
W2 = -0.000004999275539
W3 = -0.004119826095
SZS = 0.26962203
AR = 1.1061229
PIEN = 0.12
PIEE = -0.08
LIMB_DARKENING = np.array([0.407200474, 0.511650621, 0.321603086])


def _header_and_data(path: Path):
    header = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith("#"):
                header.append(line)
    return header, np.loadtxt(path, comments="#")


def _source_fractions(header: list[str]) -> np.ndarray:
    line = next(line for line in header if line.startswith("#fs:"))
    return np.asarray([float(value) for value in line.split(":", 1)[1].split()])


def _vbm(header: list[str], data: np.ndarray) -> tuple[np.ndarray, ...]:
    ephemeris = np.loadtxt(EPHEMERIS, delimiter=",", comments="#")
    with tempfile.TemporaryDirectory(prefix="roman-vbm-") as directory:
        directory = Path(directory)
        satellite_dir = directory / "satellites"
        satellite_dir.mkdir()
        (directory / "event.coordinates").write_text(
            "17:49:22.289\n-29:54:47.677\n", encoding="ascii"
        )
        rows = ["$$SOE"]
        rows.extend(" ".join(map(str, row)) + " 0.0" for row in ephemeris)
        rows.append("$$EOE")
        (satellite_dir / "satellite1.txt").write_text(
            "\n".join(rows) + "\n", encoding="ascii"
        )
        vbm = VBBinaryLensing.VBBinaryLensing()
        vbm.Tol = 1.0e-5
        vbm.SetObjectCoordinates(str(directory / "event.coordinates"), str(satellite_dir))
        vbm.parallaxsystem = 1
        vbm.t0_par_fixed = 1
        vbm.t0_par = T0
        vbm.satellite = 1
        parameters = [
            math.log(S), math.log(Q), U0, ALPHA, math.log(RHO), math.log(TE),
            T0, PIEN, PIEE, W1, W2, W3, SZS, AR,
        ]
        _, source_x, source_y, separation = vbm.BinaryLightCurveKepler(
            parameters, (data[:, 10] - 2450000.0).tolist()
        )
        source_x = np.asarray(source_x)
        source_y = np.asarray(source_y)
        separation = np.asarray(separation)
        magnification = np.empty(len(data))
        for index, (sep, x, y, observatory) in enumerate(
            zip(separation, source_x, source_y, data[:, 5].astype(int))
        ):
            # BinaryMagDark's final argument is the requested absolute
            # tolerance, not a limb-darkening coefficient.  VBM reads the
            # linear coefficient from ``a1``.
            vbm.a1 = float(LIMB_DARKENING[observatory])
            magnification[index] = vbm.BinaryMagDark(
                float(sep), Q, float(x), float(y), RHO,
                vbm.Tol,
            )
    return magnification, source_x, source_y, separation


def main() -> None:
    header, data = _header_and_data(INPUT)
    source_fraction = _source_fractions(header)
    old_true = data[:, 3].copy()
    noise = data[:, 1] - old_true
    magnification, source_x, source_y, separation = _vbm(header, data)
    obs = data[:, 5].astype(int)
    new_true = source_fraction[obs] * magnification + (1.0 - source_fraction[obs])
    data[:, 3] = new_true
    data[:, 1] = new_true + noise

    # Keep the diagnostic columns consistent with VBM's rotating-frame source.
    rotation = np.arctan2(data[:, 16], data[:, 15])
    angle = ALPHA + rotation
    tau = -source_x * np.cos(angle) - source_y * np.sin(angle)
    beta = source_x * np.sin(angle) - source_y * np.cos(angle)
    data[:, 8] = tau - (data[:, 10] - 2450000.0 - T0) / TE
    data[:, 9] = beta - U0
    data[:, 11] = tau * math.cos(ALPHA) - beta * math.sin(ALPHA)
    data[:, 12] = tau * math.sin(ALPHA) + beta * math.cos(ALPHA)

    temporary = INPUT.with_suffix(".lc.tmp")
    with temporary.open("w", encoding="ascii") as stream:
        stream.writelines(header)
        np.savetxt(stream, data, fmt="%.12g")
    temporary.replace(INPUT)


if __name__ == "__main__":
    main()
