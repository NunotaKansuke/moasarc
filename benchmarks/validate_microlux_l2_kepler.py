"""Validate microlux's VBB-compatible Kepler trajectory on the Roman fixture."""
from pathlib import Path
import importlib.util
import json
import math
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from microlux.lom import elliptic_orbital_motion_3d, elliptic_orbital_motion_3d_state
from microlux.trajectory_model import binary_mag_from_trajectory


ROOT = Path("/rogue1_8/nunota/moasarc")
FIXTURE = ROOT / "tests/data/roman_caustic_physical_gulls"


def _svi_module():
    path = ROOT / "benchmarks/run_microlux_numpyro_svi_profiled.py"
    spec = importlib.util.spec_from_file_location("microlux_l2_svi", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile_chi2(magnification, flux, sigma):
    design = np.c_[magnification, np.ones(len(magnification))]
    coef = np.linalg.lstsq(design / sigma[:, None], flux / sigma, rcond=None)[0]
    return float(np.sum(((flux - design @ coef) / sigma) ** 2))


def vbm_kepler_state(times, values):
    """Return VBM's own ``(x, y, separation)`` for convention diagnostics."""
    import VBMicrolensing
    eph = np.loadtxt(FIXTURE.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv",
                     delimiter=",", comments="#")
    with tempfile.TemporaryDirectory(prefix="microlux-vbm-state-") as temporary:
        root = Path(temporary); (root / "satellites").mkdir()
        (root / "event.coordinates").write_text("17:49:23.2536 -29:54:39.114\n")
        satellite = ["$$SOE", *(" ".join(map(str, row)) + " 0.0" for row in eph), "$$EOE"]
        (root / "satellites/satellite1.txt").write_text("\n".join(satellite) + "\n")
        vbm = VBMicrolensing.VBMicrolensing(); vbm.SetObjectCoordinates(str(root / "event.coordinates"), str(root / "satellites"))
        vbm.parallaxsystem = 1; vbm.t0_par_fixed = 1; vbm.t0_par = 11662.0; vbm.satellite = 1
        parameters = [values[key] for key in ("log_s", "log_q", "u0", "alpha_rad", "log_rho", "log_tE_days", "t0_reduced_jd", "piEN", "piEE", "w1_per_day", "w2_per_day", "w3_per_day", "sz_over_s", "a_over_r")]
        _mag, x, y, s = vbm.BinaryLightCurveKepler(parameters, np.asarray(times, float).tolist())
    return np.asarray(x), np.asarray(y), np.asarray(s)


def main():
    raw = np.loadtxt(FIXTURE / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc", comments="#")
    rows = raw[(raw[:, 5] == 0) & (np.abs(raw[:, 10] - 2461662.0) < 4.0)]
    rows = rows[np.linspace(0, len(rows) - 1, 64).astype(int)]
    times = jnp.asarray(rows[:, 10] - 2450000.0)
    truth = json.loads((FIXTURE / "physical_truth.json").read_text())
    values = dict(zip(truth["vbm_binary_light_curve_kepler"]["parameter_order"], truth["vbm_binary_light_curve_kepler"]["values"]))
    module = _svi_module()
    static_mag = np.asarray(module.make_roman_l2_magnification(11662.0)(
        values["t0_reduced_jd"], values["u0"], np.exp(values["log_tE_days"]), np.exp(values["log_rho"]),
        np.exp(values["log_q"]), np.exp(values["log_s"]), np.rad2deg(values["alpha_rad"]), values["piEN"], values["piEE"], times,
        tol=1e-6, retol=1e-6, default_strategy=(60, 120, 240, 480, 960), limb_darkening_coeff=0.358,
    ))
    # Rebuild the projector explicitly so it is available outside the SVI closure.
    rows_eph = np.loadtxt(FIXTURE.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv", delimiter=",", comments="#")
    from microlux.parallax import EarthOrbitalParallaxProjector, HeliocentricEphemeris, earth_orbital_parallax_offsets, get_earth_ephemeris
    ra, dec, distance = np.deg2rad(rows_eph[:, 1]), np.deg2rad(rows_eph[:, 2]), rows_eph[:, 3]
    l2 = distance[:, None] * np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    earth = get_earth_ephemeris(); et, er = np.asarray(earth.t), np.asarray(earth.r)
    position = np.column_stack([np.interp(rows_eph[:, 0], et, er[:, i]) for i in range(3)]) + l2
    projector = EarthOrbitalParallaxProjector(HeliocentricEphemeris(jnp.asarray(rows_eph[:, 0]), jnp.asarray(position), jnp.asarray(np.gradient(position, rows_eph[:, 0], axis=0))), 267.34689, -29.910865, 11662.0)
    dtau, dbeta = earth_orbital_parallax_offsets(times, values["piEN"], values["piEE"], projector)
    base = (times - values["t0_reduced_jd"]) / np.exp(values["log_tE_days"]) + dtau + 1j * (values["u0"] + dbeta)
    vbm_x, vbm_y, vbm_s = vbm_kepler_state(np.asarray(times), values)
    zero_parallax = dict(values); zero_parallax["piEN"] = 0.0; zero_parallax["piEE"] = 0.0
    vbm_x0, vbm_y0, _vbm_s0 = vbm_kepler_state(np.asarray(times), zero_parallax)
    unit_n = dict(zero_parallax); unit_n["piEN"] = 1.0
    unit_e = dict(zero_parallax); unit_e["piEE"] = 1.0
    vbm_xn, vbm_yn, _vbm_sn = vbm_kepler_state(np.asarray(times), unit_n)
    vbm_xe, vbm_ye, _vbm_se = vbm_kepler_state(np.asarray(times), unit_e)
    results = {"static_l2": {"finite": bool(np.isfinite(static_mag).all()), "profile_chi2": profile_chi2(static_mag, rows[:, 1], rows[:, 2]), "max_mag": float(static_mag.max())}}
    # VBM's parallax convention is not assumed.  Search only the finite set of
    # signed North/East relabellings; a near-zero state residual identifies a
    # convention issue before wasting time on an SVI fit.
    parallax_conventions = {}
    for name, pn, pe in (
        ("NE", values["piEN"], values["piEE"]), ("N_minusE", values["piEN"], -values["piEE"]),
        ("minusN_E", -values["piEN"], values["piEE"]), ("minusNE", -values["piEN"], -values["piEE"]),
        ("EN", values["piEE"], values["piEN"]), ("E_minusN", values["piEE"], -values["piEN"]),
        ("minusE_N", -values["piEE"], values["piEN"]), ("minusEN", -values["piEE"], -values["piEN"]),
    ):
        da, db = earth_orbital_parallax_offsets(times, pn, pe, projector)
        candidate, candidate_s, _candidate_angle, _candidate_sz = elliptic_orbital_motion_3d_state(
            times, -((times - values["t0_reduced_jd"]) / np.exp(values["log_tE_days"]) + da + 1j * (values["u0"] + db)),
            np.exp(values["log_s"]), values["alpha_rad"], values["w1_per_day"], values["w2_per_day"], values["w3_per_day"],
            values["sz_over_s"], values["a_over_r"], 11662.0,
        )
        parallax_conventions[name] = float(np.sqrt(np.mean((np.real(candidate) - vbm_x) ** 2 + (np.imag(candidate) - vbm_y) ** 2)))
    results["parallax_convention_xy_rms"] = parallax_conventions
    observer_conventions = {}
    for name, observer_position in (
        ("earth_plus_l2", position), ("earth_only", np.column_stack([np.interp(rows_eph[:, 0], et, er[:, i]) for i in range(3)])),
        ("l2_only", l2), ("earth_minus_l2", np.column_stack([np.interp(rows_eph[:, 0], et, er[:, i]) for i in range(3)]) - l2),
    ):
        p = EarthOrbitalParallaxProjector(HeliocentricEphemeris(jnp.asarray(rows_eph[:, 0]), jnp.asarray(observer_position), jnp.asarray(np.gradient(observer_position, rows_eph[:, 0], axis=0))), 267.34689, -29.910865, 11662.0)
        da, db = earth_orbital_parallax_offsets(times, values["piEN"], values["piEE"], p)
        candidate, _candidate_s, _angle, _sz = elliptic_orbital_motion_3d_state(times, -((times-values["t0_reduced_jd"])/np.exp(values["log_tE_days"])+da+1j*(values["u0"]+db)), np.exp(values["log_s"]), values["alpha_rad"], values["w1_per_day"], values["w2_per_day"], values["w3_per_day"], values["sz_over_s"], values["a_over_r"], 11662.0)
        observer_conventions[name] = float(np.sqrt(np.mean((np.real(candidate)-vbm_x)**2+(np.imag(candidate)-vbm_y)**2)))
    p_no_hjd = EarthOrbitalParallaxProjector(HeliocentricEphemeris(jnp.asarray(rows_eph[:, 0]), jnp.asarray(position), jnp.asarray(np.gradient(position, rows_eph[:, 0], axis=0))), 267.34689, -29.910865, 11662.0, use_HJD=False)
    da, db = earth_orbital_parallax_offsets(times, values["piEN"], values["piEE"], p_no_hjd)
    candidate, _candidate_s, _angle, _sz = elliptic_orbital_motion_3d_state(times, -((times-values["t0_reduced_jd"])/np.exp(values["log_tE_days"])+da+1j*(values["u0"]+db)), np.exp(values["log_s"]), values["alpha_rad"], values["w1_per_day"], values["w2_per_day"], values["w3_per_day"], values["sz_over_s"], values["a_over_r"], 11662.0)
    observer_conventions["earth_plus_l2_no_hjd"] = float(np.sqrt(np.mean((np.real(candidate)-vbm_x)**2+(np.imag(candidate)-vbm_y)**2)))
    results["observer_convention_xy_rms"] = observer_conventions
    # Recover the linear pi_E mapping implied by VBM directly.  Orbit geometry
    # is already identical above, so undo its rotation before comparing the
    # parallax displacement in a fixed sky frame.
    _s, alpha_t, _sz = elliptic_orbital_motion_3d(times, np.exp(values["log_s"]), values["alpha_rad"], values["w1_per_day"], values["w2_per_day"], values["w3_per_day"], values["sz_over_s"], values["a_over_r"], 11662.0)
    vbm_global = (vbm_x + 1j * vbm_y) * np.exp(1j * np.asarray(alpha_t))
    vbm_global_zero = (vbm_x0 + 1j * vbm_y0) * np.exp(1j * np.asarray(alpha_t))
    target_offset = vbm_global - vbm_global_zero
    dtn, dbn = earth_orbital_parallax_offsets(times, 1.0, 0.0, projector)
    dte, dbe = earth_orbital_parallax_offsets(times, 0.0, 1.0, projector)
    design = np.c_[np.real(-(dtn + 1j * dbn)), np.real(-(dte + 1j * dbe)), np.imag(-(dtn + 1j * dbn)), np.imag(-(dte + 1j * dbe))]
    response = np.r_[np.real(target_offset), np.imag(target_offset)]
    matrix = np.linalg.lstsq(np.vstack((design[:, :2], design[:, 2:])), response, rcond=None)[0]
    residual = response - np.vstack((design[:, :2], design[:, 2:])) @ matrix
    results["vbm_fitted_piEN_piEE"] = matrix.tolist()
    results["vbm_linear_parallax_residual_rms"] = float(np.sqrt(np.mean(residual * residual)))
    rotation_conventions = {}
    for name, candidate in (
        ("rotate_minus", -base * np.exp(-1j * np.asarray(alpha_t))),
        ("rotate_plus", -base * np.exp(+1j * np.asarray(alpha_t))),
        ("conjugate_rotate_minus", -np.conj(base) * np.exp(-1j * np.asarray(alpha_t))),
        ("conjugate_rotate_plus", -np.conj(base) * np.exp(+1j * np.asarray(alpha_t))),
    ):
        rotation_conventions[name] = float(np.sqrt(np.mean((np.real(candidate) - vbm_x) ** 2 + (np.imag(candidate) - vbm_y) ** 2)))
    results["lens_rotation_xy_rms"] = rotation_conventions
    # hmc_repro's tested microlux convention has a leading minus.  Retain the
    # old/no-minus result too: this fixture is sharp enough that the profile
    # chi2 cleanly detects a trajectory-sign mismatch.
    for name, sign, alpha in (("plus", 1.0, values["alpha_rad"]),
                              ("minus_alpha", 1.0, -values["alpha_rad"]),
                              ("hmc_convention", -1.0, values["alpha_rad"]),
                              ("hmc_minus_alpha", -1.0, -values["alpha_rad"])):
        trajectory, separation, _angle, _sz = elliptic_orbital_motion_3d_state(
            times, sign * base, np.exp(values["log_s"]), alpha, values["w1_per_day"], values["w2_per_day"], values["w3_per_day"],
            values["sz_over_s"], values["a_over_r"], 11662.0,
        )
        mag = np.asarray(binary_mag_from_trajectory(trajectory, np.exp(values["log_rho"]), np.exp(values["log_q"]), separation,
                                                     tol=1e-6, retol=1e-6, default_strategy=(60, 120, 240, 480, 960), limb_darkening_coeff=0.358))
        xy_rms = float(np.sqrt(np.mean((np.real(trajectory) - vbm_x) ** 2 + (np.imag(trajectory) - vbm_y) ** 2)))
        results[name] = {"finite": bool(np.isfinite(mag).all()), "profile_chi2": profile_chi2(mag, rows[:, 1], rows[:, 2]), "max_mag": float(mag.max()), "vbm_xy_rms": xy_rms, "vbm_separation_rms": float(np.sqrt(np.mean((np.asarray(separation) - vbm_s) ** 2)))}
    # VBM's Kepler output rotates into its instantaneous lens frame with the
    # opposite orbital-angle sign from microlux's generic helper.
    separation, angle, _sz = elliptic_orbital_motion_3d(times, np.exp(values["log_s"]), values["alpha_rad"], values["w1_per_day"], values["w2_per_day"], values["w3_per_day"], values["sz_over_s"], values["a_over_r"], 11662.0)
    trajectory = -base * jnp.exp(1j * angle)
    mag = np.asarray(binary_mag_from_trajectory(trajectory, np.exp(values["log_rho"]), np.exp(values["log_q"]), separation, tol=1e-6, retol=1e-6, default_strategy=(60, 120, 240, 480, 960), limb_darkening_coeff=0.358))
    results["hmc_rotate_plus"] = {"finite": bool(np.isfinite(mag).all()), "profile_chi2": profile_chi2(mag, rows[:, 1], rows[:, 2]), "max_mag": float(mag.max()), "vbm_xy_rms": float(np.sqrt(np.mean((np.real(trajectory)-vbm_x)**2+(np.imag(trajectory)-vbm_y)**2)))}
    # A VBM-derived, fixed observer-offset table is still used by microlux for
    # all magnification/gradients.  This isolates whether residual mismatch is
    # ephemeris convention or finite-source magnification itself.
    rotation_back = np.exp(-1j * np.asarray(angle))
    delta_n = (vbm_xn + 1j * vbm_yn - (vbm_x0 + 1j * vbm_y0)) * rotation_back
    delta_e = (vbm_xe + 1j * vbm_ye - (vbm_x0 + 1j * vbm_y0)) * rotation_back
    calibrated_global = -((np.asarray(times) - values["t0_reduced_jd"]) / np.exp(values["log_tE_days"]) + 1j * values["u0"]) + values["piEN"] * delta_n + values["piEE"] * delta_e
    calibrated = jnp.asarray(calibrated_global) * jnp.exp(1j * angle)
    calibrated_mag = np.asarray(binary_mag_from_trajectory(calibrated, np.exp(values["log_rho"]), np.exp(values["log_q"]), separation, tol=1e-6, retol=1e-6, default_strategy=(60, 120, 240, 480, 960), limb_darkening_coeff=0.358))
    results["vbm_calibrated_offsets"] = {"profile_chi2": profile_chi2(calibrated_mag, rows[:, 1], rows[:, 2]), "vbm_xy_rms": float(np.sqrt(np.mean((np.real(calibrated)-vbm_x)**2+(np.imag(calibrated)-vbm_y)**2))), "max_mag": float(calibrated_mag.max())}
    output = ROOT / "runs/microlux_l2_kepler_validation.json"
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    main()
