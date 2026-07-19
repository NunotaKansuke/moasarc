"""Physical-closure regression for the fast Roman GULLS fixture."""

import json
from pathlib import Path

import numpy as np


TRUTH = Path(__file__).parent / "data/roman_fast_binary_gulls/physical_truth.json"


def test_fast_roman_physical_truth_closes_the_microlensing_relations():
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    source = truth["source"]
    lens = truth["lens_system"]
    planet = truth["planet"]
    vbm = truth["vbm_binary_light_curve_kepler"]
    values = dict(zip(vbm["parameter_order"], vbm["values"]))

    assert np.isclose(truth["finite_source"]["rho"], source["theta_star_mas"] / lens["theta_e_mas"])
    assert np.isclose(lens["pi_e"], np.hypot(lens["pi_e_n"], lens["pi_e_e"]))
    assert np.isclose(lens["pi_rel_mas"], lens["theta_e_mas"] * lens["pi_e"])
    assert np.isclose(lens["distance_kpc"], 1.0 / (1.0 / source["distance_kpc"] + lens["pi_rel_mas"]))
    assert np.isclose(lens["total_mass_msun"], lens["theta_e_mas"] / (8.1429 * lens["pi_e"]))
    assert np.isclose(lens["total_mass_msun"], lens["host_mass_msun"] * (1.0 + planet["mass_ratio"]))
    assert np.isclose(planet["mass_mearth"], planet["mass_ratio"] * lens["host_mass_msun"] * 332946.0487)
    assert np.isclose(planet["period_years"], np.sqrt(planet["semimajor_axis_au"] ** 3 / lens["total_mass_msun"]))
    assert np.isclose(planet["projected_separation_au_at_t0"], planet["separation_theta_e_at_t0"] * lens["physical_einstein_radius_au"])
    assert np.isclose(vbm["vbm_fit_t0_jd"], vbm["simulation_zero_jd"] + vbm["simulation_t0_day"])
    assert np.isclose(
        vbm["vbm_fit_t0_reduced_jd"],
        vbm["vbm_fit_t0_jd"] - vbm["vbm_time_origin_jd"],
    )
    assert np.isclose(values["t0_reduced_jd"], vbm["vbm_fit_t0_reduced_jd"])
    assert np.isclose(values["log_s"], np.log(planet["separation_theta_e_at_t0"]))
    assert np.isclose(values["alpha_rad"], np.deg2rad(planet["vbm_kepler"]["alpha0_deg"]))
