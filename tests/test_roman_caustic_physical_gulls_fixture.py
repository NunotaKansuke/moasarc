"""Physical-closure regression for the Roman planetary-caustic GULLS fixture."""

import json
from pathlib import Path

import numpy as np


TRUTH = Path(__file__).parent / "data/roman_caustic_physical_gulls/physical_truth.json"


def test_caustic_physical_roman_truth_closes_the_microlensing_relations():
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    constants = truth["constants"]
    source = truth["source"]
    lens = truth["lens_system"]
    planet = truth["planet"]
    vbm = truth["vbm_binary_light_curve_kepler"]
    values = dict(zip(vbm["parameter_order"], vbm["values"]))

    assert np.isclose(truth["finite_source"]["rho"], source["theta_star_mas"] / lens["theta_e_mas"])
    assert np.isclose(lens["pi_e"], np.hypot(lens["pi_e_n"], lens["pi_e_e"]))
    assert np.isclose(lens["pi_rel_mas"], lens["theta_e_mas"] * lens["pi_e"])
    assert np.isclose(lens["distance_kpc"], 1.0 / (1.0 / source["distance_kpc"] + lens["pi_rel_mas"]))
    assert np.isclose(lens["total_mass_msun"], lens["theta_e_mas"] / (constants["kappa_mas_per_msun"] * lens["pi_e"]))
    assert np.isclose(lens["total_mass_msun"], lens["host_mass_msun"] * (1.0 + planet["mass_ratio"]))
    assert np.isclose(
        planet["mass_mearth"],
        planet["mass_ratio"] * lens["host_mass_msun"] * constants["earth_masses_per_solar_mass"],
    )
    assert np.isclose(planet["period_years"], np.sqrt(planet["semimajor_axis_au"] ** 3 / lens["total_mass_msun"]))
    assert np.isclose(
        vbm["vbm_fit_t0_reduced_jd"],
        vbm["vbm_fit_t0_jd"] - 2450000.0,
    )
    assert np.isclose(values["t0_reduced_jd"], vbm["vbm_fit_t0_reduced_jd"])
    assert np.isclose(values["log_s"], np.log(planet["separation_theta_e_at_t0"]))
    assert np.isclose(values["alpha_rad"], np.deg2rad(planet["vbm_kepler"]["alpha0_deg"]))
    assert np.isclose(values["log_q"], np.log(planet["mass_ratio"]))
    assert np.isclose(values["log_rho"], np.log(truth["finite_source"]["rho"]))
    assert np.isclose(values["log_tE_days"], np.log(lens["t_e_days"]))
    assert np.isclose(values["w1_per_day"], planet["vbm_kepler"]["w1_per_day"])
    assert np.isclose(values["sz_over_s"], planet["vbm_kepler"]["sz_over_s"])
    assert np.isclose(values["a_over_r"], planet["vbm_kepler"]["a_over_r"])
