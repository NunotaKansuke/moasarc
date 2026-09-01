"""Optimizer integration checks on the generated Roman event.

This intentionally keeps the injected parallax, because the peak-caustic
geometry cannot be represented by a static observer. Kepler motion is
disabled for this first optimizer-level regression; all nine static-binary
parameters, including piEN/piEE, remain free.
"""

import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).parent / "data/roman_binary_orbit_gulls"
LIGHT_CURVE = ROOT / "roman_binary_orbit/roman_binary_orbit_0_0_9001.det.lc"


def _parallax_problem():
    pytest.importorskip("lcbinint")
    import moasarc
    from moasarc.priors import LogUniform, Uniform

    raw = np.loadtxt(LIGHT_CURVE, comments="#")
    ephemeris = np.loadtxt(ROOT / "roman_l2_ephemeris.csv", delimiter=",", comments="#")
    truth = json.loads((ROOT / "physical_truth.json").read_text())
    state = truth["vbm_binary_light_curve_kepler"]
    values = dict(zip(state["parameter_order"], state["values"]))
    t0 = state["vbm_fit_t0_jd"]
    selected = (raw[:, 5] == 0) & (np.abs(raw[:, 10] - t0) < 0.05)
    event = moasarc.Event(sky=moasarc.SkyCoord(267.3428728814, -29.9132437429))
    event.add(moasarc.LightCurveData(
        raw[selected, 10], raw[selected, 1], raw[selected, 2], name="F146",
        site=moasarc.Site("space", ephemeris),
        limb_darkening=moasarc.LimbDarkening.linear(0.407200474),
    ))
    model = moasarc.Model("lcbinint", event=event, physics=moasarc.Microlensing(
        parallax=True, orbital_motion="static", t_ref=t0,
    ))
    model.likelihood("gaussian", flux="fit")
    for name, prior in [
        ("t0", Uniform(t0 - 0.04, t0 + 0.04)), ("u0", Uniform(0.018, 0.032)),
        ("tE", Uniform(54.0, 66.0)),
        ("alpha", Uniform(values["alpha_rad"] - 0.12, values["alpha_rad"] + 0.12)),
        ("rho", LogUniform(0.00065, 0.0011)), ("s", LogUniform(0.98, 1.14)),
        ("q", LogUniform(0.00065, 0.0015)), ("piEN", Uniform(0.06, 0.18)),
        ("piEE", Uniform(-0.14, -0.02)),
    ]:
        model.param(name, prior)
    initial = [
        t0, 0.025, 60.0, values["alpha_rad"], values["log_rho"],
        values["log_s"], values["log_q"], 0.1007323, -0.0398283,
    ]
    return model, initial


@pytest.mark.parametrize("factory", [
    lambda moasarc, initial: moasarc.optimize.LevenbergMarquardt(
        initial, max_iterations=100, tolerance=1.0e-5),
    lambda moasarc, initial: moasarc.optimize.NelderMead(
        initial, max_iterations=300, tolerance=1.0e-3),
    lambda moasarc, initial: moasarc.optimize.Powell(
        initial, max_iterations=100, tolerance=1.0e-3),
    lambda moasarc, initial: moasarc.optimize.Minuit(
        initial, max_calls=400, tolerance=2.0),
    lambda moasarc, initial: moasarc.optimize.CMAES(
        initial, sigma=0.01, population_size=12, max_iterations=30,
        tolerance=0.01, seed=3),
    lambda moasarc, initial: moasarc.optimize.DifferentialEvolution(
        population_size=12, max_iterations=30, seed=3, initial=initial,
        initial_radius=0.01, tolerance=0.01, stagnation_iterations=5),
])
def test_every_optimizer_converges_on_fully_free_roman_parallax_model(factory):
    import moasarc

    model, initial = _parallax_problem()
    initial_value = model.log_prob(initial)
    optimizer = factory(moasarc, initial)
    result = optimizer.maximize(model)

    assert result.converged, result.message
    assert result.value >= initial_value - 1.0e-10
    assert len(result.position) == 9
    assert 0.06 <= result.position[7] <= 0.18
    assert -0.14 <= result.position[8] <= -0.02


def test_ensemble_sampler_runs_from_a_fully_free_roman_parallax_ensemble():
    """Smoke-test actual posterior transitions, not just optimizer calls."""
    import moasarc

    model, center = _parallax_problem()
    bounds = np.asarray(model.optimizer_bounds)
    rng = np.random.default_rng(12)
    positions = np.asarray(center) + rng.normal(size=(12, 9)) * (
        (bounds[:, 1] - bounds[:, 0]) * 2.0e-4
    )
    positions = np.clip(positions, bounds[:, 0], bounds[:, 1])
    sampler = moasarc.sample.EnsembleSampler(nwalkers=12, seed=13)
    state = sampler.init_state(model, positions.tolist())
    assert np.all(np.isfinite(state.log_prob))
    for _ in range(20):
        sampler.step(model, state)
    chain = sampler.collect(model, state)
    assert chain.get_chain().shape == (20, 12, 9)
    assert np.all(np.isfinite(chain.get_log_prob()))
    assert 0.1 < chain.acceptance_fraction < 0.9
