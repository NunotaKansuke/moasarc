"""Regression checks for the real Roman binary-lens GULLS fixture."""

import json
from pathlib import Path

import numpy as np
import pytest


FIXTURE = (
    Path(__file__).parent
    / "data/roman_binary_orbit_gulls/roman_binary_orbit/"
    "roman_binary_orbit_0_0_9001.det.lc"
)


def _header(path: Path, name: str) -> list[float]:
    prefix = f"#{name}:"
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith(prefix):
                return [float(value) for value in line.split(":", 1)[1].split()]
    raise AssertionError(f"missing {prefix} header")


def test_roman_binary_orbit_gulls_fixture_preserves_the_injected_effects():
    planet = _header(FIXTURE, "Planet")
    event = _header(FIXTURE, "Event")
    data = np.loadtxt(FIXTURE, comments="#")

    assert data.shape == (9_145, 17)
    assert np.allclose(event, [0.025, 70.0, 206.741143614, 60.0, 0.000841174147])
    # GULLS writes [planet mass, semimajor axis, inclination, phase, q, s, period].
    assert np.isclose(planet[4], 1.0e-3)
    assert np.isclose(planet[5], 1.058298732)

    observatory_ids, counts = np.unique(data[:, 5].astype(int), return_counts=True)
    assert observatory_ids.tolist() == [0, 1, 2]
    assert counts.tolist() == [8_569, 288, 288]

    # Roman's orbital parallax is nonzero, and the binary moves appreciably.
    assert np.ptp(data[:, 8]) > 0.02
    assert np.ptp(data[:, 9]) > 0.03
    assert np.ptp(data[:, 13:17]) > 0.1
    # Lock the VBM-coordinate trajectory, not merely that an anomaly exists.
    # The previous GULLS implementation inverted both source coordinates for
    # its Kepler path; that changes a q != 1 binary-lens light curve.
    peak = np.argmax(data[:, 3])
    np.testing.assert_allclose(data[peak, 0], 206.75038715, rtol=0.0, atol=1.0e-8)
    np.testing.assert_allclose(data[peak, 3], 58.7185337481, rtol=0.0, atol=1.0e-8)


def test_roman_binary_orbit_fixture_records_band_specific_limb_darkening():
    event_table = FIXTURE.parents[1] / "event.csv"
    values = np.genfromtxt(event_table, delimiter=",", names=True)
    output_coefficients = _header(FIXTURE, "LimbDarkeningU")

    assert np.isclose(values["limb_darkening_u_obs0"], 0.407200474)  # F146
    assert np.isclose(values["limb_darkening_u_obs1"], 0.511650621)  # F087
    assert np.isclose(values["limb_darkening_u_obs2"], 0.321603086)  # F213
    assert output_coefficients == [0.407200474, 0.511650621, 0.321603086]


def test_roman_binary_orbit_physical_truth_closes_the_microlensing_relations():
    truth_path = FIXTURE.parents[1] / "physical_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    source = truth["source"]
    lens = truth["lens_system"]
    planet = truth["planet"]

    assert np.isclose(
        truth["finite_source"]["rho"], source["theta_star_mas"] / lens["theta_e_mas"]
    )
    assert np.isclose(lens["pi_e"], np.hypot(lens["pi_e_n"], lens["pi_e_e"]))
    assert np.isclose(lens["pi_rel_mas"], lens["theta_e_mas"] * lens["pi_e"])
    assert np.isclose(
        lens["distance_kpc"],
        1.0 / (1.0 / source["distance_kpc"] + lens["pi_rel_mas"]),
    )
    assert np.isclose(
        lens["total_mass_msun"], lens["theta_e_mas"] / (8.144 * lens["pi_e"])
    )
    assert np.isclose(lens["total_mass_msun"], lens["host_mass_msun"] * (1.0 + planet["mass_ratio"]))
    assert np.isclose(planet["mass_mearth"], planet["mass_ratio"] * lens["host_mass_msun"] * 332946.0487)
    assert np.isclose(
        planet["period_years"],
        np.sqrt(planet["semimajor_axis_au"] ** 3 / lens["total_mass_msun"]),
    )
    assert truth["planet"]["vbm_kepler"]["a_over_r"] > 0.5

    vbm = truth["vbm_binary_light_curve_kepler"]
    values = dict(zip(vbm["parameter_order"], vbm["values"]))
    assert np.isclose(
        vbm["vbm_fit_t0_jd"], vbm["simulation_zero_jd"] + values["t0_day"]
    )
    assert np.isclose(values["log_s"], np.log(planet["separation_theta_e_at_t0"]))
    assert np.isclose(values["log_q"], np.log(planet["mass_ratio"]))
    assert np.isclose(values["log_rho"], np.log(truth["finite_source"]["rho"]))
    assert np.isclose(values["alpha_rad"], np.deg2rad(planet["vbm_kepler"]["alpha0_deg"]))


def test_roman_ephemeris_is_usable_as_a_vbm_space_site_table():
    """Guard the JD convention required when piEN/piEE are free."""
    truth = json.loads((FIXTURE.parents[1] / "physical_truth.json").read_text())
    ephemeris = np.loadtxt(
        FIXTURE.parents[1] / "roman_l2_ephemeris.csv", delimiter=",", comments="#"
    )
    data = np.loadtxt(FIXTURE, comments="#")

    assert ephemeris.shape[1] == 4
    assert np.all(np.diff(ephemeris[:, 0]) > 0.0)
    assert ephemeris[0, 0] <= data[:, 10].min()
    assert ephemeris[-1, 0] >= data[:, 10].max()
    assert np.allclose(data[:, 10] - data[:, 0], truth["vbm_binary_light_curve_kepler"]["simulation_zero_jd"])


def test_roman_fixture_five_parameter_lm_fit_converges_with_high_order_truth_fixed():
    """Exercise the real finite-source Roman event, not a toy posterior.

    The high-order terms are held at their injected VBM values here: this is a
    local LM regression for the ``t0,u0,tE,alpha,rho`` subproblem.  The broad
    14-D search is intentionally left to CMA-ES/DE followed by this local fit.
    """
    pytest.importorskip("lcbinint")
    import moasarc
    from moasarc.priors import LogUniform, Uniform

    truth = json.loads((FIXTURE.parents[1] / "physical_truth.json").read_text())
    vbm = truth["vbm_binary_light_curve_kepler"]
    values = dict(zip(vbm["parameter_order"], vbm["values"]))
    data = np.loadtxt(FIXTURE, comments="#")
    ephemeris = np.loadtxt(
        FIXTURE.parents[1] / "roman_l2_ephemeris.csv", delimiter=",", comments="#"
    )
    t0 = vbm["vbm_fit_t0_jd"]
    selected = (data[:, 5] == 0) & (np.abs(data[:, 10] - t0) < 0.22)
    event = moasarc.Event(sky=moasarc.SkyCoord(267.3428728814, -29.9132437429))
    event.add(moasarc.LightCurveData(
        data[selected, 10], data[selected, 1], data[selected, 2], name="F146",
        site=moasarc.Site("space", ephemeris),
        limb_darkening=moasarc.LimbDarkening.linear(0.407200474),
    ))
    model = moasarc.Model("lcbinint", event=event, physics=moasarc.Microlensing(
        parallax=True, orbital_motion="kepler", t_ref=t0,
    ))
    model.likelihood("gaussian", flux="fit")
    for name, value in {
        "s": np.exp(values["log_s"]), "q": np.exp(values["log_q"]),
        "piEN": values["piEN"], "piEE": values["piEE"],
        "g1": values["w1_per_day"], "g2": values["w2_per_day"],
        "g3": values["w3_per_day"], "lom_szs": values["sz_over_s"],
        "lom_ar": values["a_over_r"],
    }.items():
        model.fixed(name, value)
    for name, prior in [
        ("t0", Uniform(t0 - 0.06, t0 + 0.06)), ("u0", Uniform(0.018, 0.032)),
        ("tE", Uniform(54.0, 66.0)),
        ("alpha", Uniform(values["alpha_rad"] - 0.14, values["alpha_rad"] + 0.14)),
        ("rho", LogUniform(0.00065, 0.0011)),
    ]:
        model.param(name, prior)
    initial = [t0 + 0.004, 0.026, 60.7, values["alpha_rad"] + 0.015, np.log(0.00088)]
    initial_value = model.log_prob(initial)
    result = moasarc.optimize.LevenbergMarquardt(
        initial, max_iterations=80, tolerance=1.0e-7,
    ).maximize(model)
    assert result.converged
    assert result.value > initial_value + 1000.0
