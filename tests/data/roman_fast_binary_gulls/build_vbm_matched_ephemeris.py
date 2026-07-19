"""Build an lcbinint site table whose total parallax matches VBM.

The physical input table is Roman's geocentric position.  lcbinint and VBM
use slightly different annual Earth ephemerides.  Because parallax is linear
in piEN/piEE, two unit-vector trajectories determine a sky-plane correction
that can be added to the site table without specializing it to the injected
parallax vector.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import lcbinint
import numpy as np
import VBBinaryLensing


ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv"
OUTPUT = ROOT / "roman_l2_vbm_matched_ephemeris.csv"
TREF = 11662.0
RA = 267.3428728814
DEC = -29.9132437429
COS_OBLIQUITY = 0.9174820003578725
SIN_OBLIQUITY = 0.3977772982704228
STEP_DAYS = 0.02


def _densify(table: np.ndarray) -> np.ndarray:
    """Interpolate the physical Roman offset in Cartesian space.

    The source can cross RA=0, so interpolating the tabulated angles directly
    would introduce a discontinuity.  VBM linearly interpolates its input
    ephemeris; this denser table also makes the annual-ephemeris correction
    effectively exact across the 15-minute Roman cadence.
    """
    times = np.arange(table[0, 0], table[-1, 0] + 0.5 * STEP_DAYS, STEP_DAYS)
    ra = np.deg2rad(table[:, 1])
    dec = np.deg2rad(table[:, 2])
    distance = table[:, 3]
    xyz = np.column_stack([
        distance * np.cos(dec) * np.cos(ra),
        distance * np.cos(dec) * np.sin(ra),
        distance * np.sin(dec),
    ])
    dense = np.column_stack([
        np.interp(times, table[:, 0], xyz[:, axis]) for axis in range(3)
    ])
    radius = np.linalg.norm(dense, axis=1)
    return np.column_stack([
        times,
        np.rad2deg(np.arctan2(dense[:, 1], dense[:, 0])) % 360.0,
        np.rad2deg(np.arcsin(dense[:, 2] / radius)),
        radius,
    ])


def _vbm(ephemeris: np.ndarray, evaluation_times: np.ndarray | None = None):
    with tempfile.TemporaryDirectory(prefix="roman-vbm-ephemeris-") as directory:
        directory = Path(directory)
        satellites = directory / "satellites"
        satellites.mkdir()
        (directory / "event.coordinates").write_text(
            "17:49:22.289\n-29:54:47.677\n", encoding="ascii"
        )
        rows = ["$$SOE"]
        rows.extend(" ".join(map(str, row)) + " 0.0" for row in ephemeris)
        rows.append("$$EOE")
        (satellites / "satellite1.txt").write_text(
            "\n".join(rows) + "\n", encoding="ascii"
        )
        vbm = VBBinaryLensing.VBBinaryLensing()
        vbm.SetObjectCoordinates(str(directory / "event.coordinates"), str(satellites))
        vbm.parallaxsystem = 1
        vbm.t0_par_fixed = 1
        vbm.t0_par = TREF
        vbm.satellite = 1
        if evaluation_times is None:
            evaluation_times = ephemeris[:, 0]
        times = (evaluation_times - 2450000.0).tolist()
        north = vbm.PSPLLightCurveParallax(
            [0.0, math.log(30.0), TREF, 1.0, 0.0], times
        )
        east = vbm.PSPLLightCurveParallax(
            [0.0, math.log(30.0), TREF, 0.0, 1.0], times
        )
    return tuple(np.asarray(values) for values in north[1:]), tuple(
        np.asarray(values) for values in east[1:]
    )


def _lcbinint(ephemeris: np.ndarray, pi_n: float, pi_e: float):
    times = ephemeris[:, 0] - 2450000.0
    curve = lcbinint.LightCurve(
        parallax=True,
        sky=lcbinint.obs.SkyCoord(RA, DEC),
        site=lcbinint.obs.Site("space", ephemeris),
        t_ref=TREF,
        options=lcbinint.Options(coordinates="vbm"),
    )
    trajectory = curve.source_trajectory(
        times, t0=TREF, tE=30.0, u0=0.0, alpha=0.0,
        s=1.0, q=0.001, rho=0.0, piEN=pi_n, piEE=pi_e,
    )
    return np.asarray(trajectory.x), np.asarray(trajectory.y)


def main() -> None:
    physical = np.loadtxt(INPUT, delimiter=",", comments="#")
    table = _densify(physical)
    # Keep VBM's canonical sparse satellite file unchanged. Its legacy
    # satellite interpolator is sensitive to the table cadence, so supplying
    # the dense working grid as the satellite file changes the trajectory.
    vbm_n, vbm_e = _vbm(physical, table[:, 0])
    lc_n = _lcbinint(table, 1.0, 0.0)
    lc_e = _lcbinint(table, 0.0, 1.0)
    # VBM reports the opposite binary-coordinate orientation used by
    # lcbinint's reciprocal-q VBM adapter.
    dx_n = -vbm_n[0] - lc_n[0]
    dy_n = -vbm_n[1] - lc_n[1]
    dx_e = -vbm_e[0] - lc_e[0]
    dy_e = -vbm_e[1] - lc_e[1]
    radial_projection = 0.5 * (dx_n - dy_e)
    tangential_projection = 0.5 * (dy_n + dx_e)

    ra = math.radians(RA)
    dec = math.radians(DEC)
    obj = np.array([
        math.cos(ra) * math.cos(dec),
        math.sin(ra) * math.cos(dec) * COS_OBLIQUITY + math.sin(dec) * SIN_OBLIQUITY,
        -math.sin(ra) * math.cos(dec) * SIN_OBLIQUITY + math.sin(dec) * COS_OBLIQUITY,
    ])
    north_2000 = np.array([0.0, SIN_OBLIQUITY, COS_OBLIQUITY])
    radial = -north_2000 + obj * np.dot(north_2000, obj)
    radial /= np.linalg.norm(radial)
    tangential = np.cross(radial, obj)

    row_ra = np.deg2rad(table[:, 1])
    row_dec = np.deg2rad(table[:, 2])
    distance = table[:, 3]
    equator = distance * np.cos(row_dec) * np.cos(row_ra)
    quad = distance * np.cos(row_dec) * np.sin(row_ra)
    north = distance * np.sin(row_dec)
    positions = np.column_stack([
        equator,
        quad * COS_OBLIQUITY + north * SIN_OBLIQUITY,
        -quad * SIN_OBLIQUITY + north * COS_OBLIQUITY,
    ])
    positions += radial_projection[:, None] * radial
    positions += tangential_projection[:, None] * tangential

    equator = positions[:, 0]
    quad = positions[:, 1] * COS_OBLIQUITY - positions[:, 2] * SIN_OBLIQUITY
    north = positions[:, 1] * SIN_OBLIQUITY + positions[:, 2] * COS_OBLIQUITY
    distance = np.linalg.norm(positions, axis=1)
    output = np.column_stack([
        table[:, 0],
        np.rad2deg(np.arctan2(quad, equator)) % 360.0,
        np.rad2deg(np.arcsin(north / distance)),
        distance,
    ])
    np.savetxt(
        OUTPUT, output, delimiter=",", fmt="%.15g",
        header="JD,RA_deg,Dec_deg,distance_AU; effective table matching VBM annual+Roman parallax",
    )


if __name__ == "__main__":
    main()
