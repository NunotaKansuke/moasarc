"""Fixed Roman observer-offset table calibrated from VBM once per fixture.

VBM's satellite ephemeris convention is not reproduced by microlux's generic
Earth projector for this GULLS fixture.  This module extracts VBM's *linear*
parallax response in a non-rotating source frame, then leaves all subsequent
magnification and differentiation to microlux/JAX.  The table is independent
of fitted pi_E and can therefore safely be treated as static data in NumPyro.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path("/rogue1_8/nunota/moasarc")
FIXTURE = ROOT / "tests/data/roman_caustic_physical_gulls"
CACHE = ROOT / "runs/microlux_vbm_roman_l2_parallax_table.npz"


def _state(times, values):
    import VBMicrolensing
    eph = np.loadtxt(FIXTURE.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv",
                     delimiter=",", comments="#")
    with tempfile.TemporaryDirectory(prefix="microlux-vbm-offset-") as temporary:
        root = Path(temporary); (root / "satellites").mkdir()
        (root / "event.coordinates").write_text("17:49:23.2536 -29:54:39.114\n")
        lines = ["$$SOE", *(" ".join(map(str, row)) + " 0.0" for row in eph), "$$EOE"]
        (root / "satellites/satellite1.txt").write_text("\n".join(lines) + "\n")
        vbm = VBMicrolensing.VBMicrolensing()
        vbm.SetObjectCoordinates(str(root / "event.coordinates"), str(root / "satellites"))
        vbm.parallaxsystem = 1; vbm.t0_par_fixed = 1; vbm.t0_par = values["t0_reduced_jd"]; vbm.satellite = 1
        order = ("log_s", "log_q", "u0", "alpha_rad", "log_rho", "log_tE_days", "t0_reduced_jd", "piEN", "piEE", "w1_per_day", "w2_per_day", "w3_per_day", "sz_over_s", "a_over_r")
        _mag, x, y, _s = vbm.BinaryLightCurveKepler([values[key] for key in order], times.tolist())
    return np.asarray(x) + 1j * np.asarray(y)


def load_or_build(times=None, cache=CACHE):
    """Return sorted times and source-frame global responses ``dW/dpiE``."""
    cache = Path(cache)
    if cache.exists():
        data = np.load(cache)
        return data["time"], data["delta_n"], data["delta_e"]
    if times is None:
        raw = np.loadtxt(FIXTURE / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc", comments="#")
        times = raw[:, 10] - 2450000.0
    times = np.unique(np.asarray(times, float))
    payload = json.loads((FIXTURE / "physical_truth.json").read_text())
    values = dict(zip(payload["vbm_binary_light_curve_kepler"]["parameter_order"], payload["vbm_binary_light_curve_kepler"]["values"]))
    zero = dict(values); zero["piEN"] = 0.0; zero["piEE"] = 0.0
    unit_n = dict(zero); unit_n["piEN"] = 1.0
    unit_e = dict(zero); unit_e["piEE"] = 1.0
    # VBM reports lens-frame positions.  Its fixture-compatible Kepler frame
    # is W_lens = W_sky exp(+i alpha(t)); undo that fixed rotation here.
    from microlux.lom import elliptic_orbital_motion_3d
    _s, angle, _sz = elliptic_orbital_motion_3d(
        times, np.exp(values["log_s"]), values["alpha_rad"], values["w1_per_day"],
        values["w2_per_day"], values["w3_per_day"], values["sz_over_s"], values["a_over_r"],
        values["t0_reduced_jd"],
    )
    undo = np.exp(-1j * np.asarray(angle))
    base = _state(times, zero) * undo
    delta_n = (_state(times, unit_n) * undo - base)
    delta_e = (_state(times, unit_e) * undo - base)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, time=times, delta_n=delta_n, delta_e=delta_e)
    return times, delta_n, delta_e
