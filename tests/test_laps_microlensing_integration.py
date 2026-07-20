"""End-to-end LAPS test with a high-order microlensing model and gapmoe.

This deliberately uses a small analytic Galactic density rather than a
pre-generated ``genulens`` histogram.  The *parameter transform*, Jacobian,
orbital derived quantities, batch evaluation, and the ``Model.galactic_prior``
integration are nevertheless the real gapmoe implementations.  A production
analysis replaces ``_synthetic_galaxy`` with ``gapmoe.Model`` built from the
event's prepared histogram.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import moasarc
from moasarc.laps import StudentTMixture, run_distillation, run_laps_smc

from _pocomc_seed import seed_everything

gapmoe = pytest.importorskip("gapmoe")
pytest.importorskip("lcbinint")
pytest.importorskip("pocomc")

import jax.numpy as jnp
from gapmoe.priors.parameterized import ParameterizedGalaxyModel


class _SyntheticGalacticDensity:
    """JAX-compatible stand-in for an event-local histogram density.

    The density is intentionally simple; using it lets this test exercise the
    real gapmoe binary circular mapping without requiring a large generated
    Galactic histogram artifact in the source tree.
    """

    distance = SimpleNamespace(
        distance_pc=np.asarray([2000.0, 4000.0, 6000.0, 8000.0])
    )

    def log_density(self, ml, dl, ds, mu_n, mu_e):
        return -(ml + dl + ds + 0.01 * jnp.hypot(mu_n, mu_e))


def _synthetic_galaxy():
    density = _SyntheticGalacticDensity()
    selected_prior = SimpleNamespace(density=density, include_event_rate=False)

    def log_density(physical, *, magnitudes=None, context=None):
        del magnitudes, context
        return density.log_density(*physical)

    # This is the minimal galaxy-state protocol consumed by gapmoe's public
    # ParameterizedGalaxyModel.  It retains the real ParamType/JAX machinery
    # while avoiding an external pre_gapmoe run in the unit-test environment.
    galaxy_state = SimpleNamespace(
        density=density,
        _selected_prior=selected_prior,
        _conditional_prior=selected_prior,
        log_density=log_density,
    )
    return ParameterizedGalaxyModel(
        galaxy_state,
        gapmoe.ParamType(lens="binary", parallax=True, orbital_motion="circular"),
    )


def _high_order_model():
    event = moasarc.Event("synthetic-high-order", sky=moasarc.SkyCoord(269.25, -29.0))
    for name, longitude in (("A", 170.46), ("B", -70.40)):
        time = np.linspace(7999.7, 8000.3, 13)
        event.add(
            moasarc.LightCurveData(
                time,
                np.full(len(time), 100.0),
                np.full(len(time), 2.0),
                name=name,
                site=moasarc.Site("ground", -30.0, longitude),
                limb_darkening=moasarc.LimbDarkening.linear(0.4),
            )
        )

    model = moasarc.Model(
        engine="lcbinint",
        event=event,
        physics=moasarc.Microlensing(
            parallax=True,
            terrestrial=True,
            orbital_motion="circular",
            t_ref=8000.0,
        ),
    )
    model.param("t0", moasarc.Normal(8000.0, 0.08))
    model.param("u0", moasarc.Normal(0.1, 0.02))
    for name, value in {
        "tE": 50.0,
        "rho": 0.005,
        "q": 0.1,
        "s": 1.0,
        "alpha": 0.5,
        "piEN": 0.1,
        "piEE": 0.05,
        "g1": -0.0001,
        "g2": -0.0001,
        "g3": -0.01,
    }.items():
        model.fixed(name, value)

    @model.guard
    def valid_u0(u0):
        return u0 > 0.02

    model.likelihood("gaussian", flux="fit")
    model.galactic_prior(
        _synthetic_galaxy(), context={"thS": 0.5, "vEarth": (28.0, -3.0)}
    )
    return model


def test_laps_runs_with_high_order_light_curve_and_gapmoe_mapping():
    model = _high_order_model()
    probes = np.asarray([[8000.0, 0.1], [8000.02, 0.11]])
    components = model.log_prob_components(probes[0])

    # The real lcbinint high-order trajectory and gapmoe circular mapping both
    # contribute to the target evaluated by the LAPS bridge.
    assert np.isfinite(model.log_prob_batch(probes)).all()
    assert {"light_curve_likelihood", "galactic_prior"}.issubset(components)

    initial_reference = StudentTMixture(
        np.asarray([8000.0, 0.1]),
        scales=(1.0, 3.0),
        base_scale=np.asarray([0.03, 0.01]),
        df=5.0,
    )
    reference, history = run_distillation(
        model,
        initial_reference,
        max_iterations=1,
        n_pilot=64,
        held_out_fraction=0.25,
        rho_train=0.5,
        seed=4,
    )
    seed_everything(9)
    result = run_laps_smc(
        model,
        reference,
        n_total=64,
        n_evidence=0,
        progress=False,
        n_effective=32,
        n_active=16,
        n_steps=1,
        n_max_steps=2,
        precondition=False,
        random_state=9,
    )

    assert len(history) >= 2
    assert np.isfinite(result["log_target"]).all()
    assert result["weights"].sum() == pytest.approx(1.0)
    assert {"light_curve_likelihood", "galactic_prior"}.issubset(
        result["log_prob_components"]
    )
    assert np.allclose(
        result["log_target"],
        result["log_likelihood"] + result["log_scientific_prior"],
    )
