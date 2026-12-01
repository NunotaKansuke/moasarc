"""H1-4 smoke test: real gapmoe ``distance="sample"`` with an explicit DS block.

Follows the synthetic-density pattern of
``test_laps_microlensing_integration.py``: the Galactic density is a small
analytic function, but the ``ParamType(parallax=True, distance="sample")``
physical mapping (theta including DS -> (ML, DL, DS, muN, muE)), the JAX
machinery, and the ``Model.galactic_prior`` integration are the real gapmoe
implementations.  The plan-9 H1 point: this is the one case where the
explicit-z route needs *zero* gapmoe changes.

The Galactic density carries a Gaussian bump in DS so the DS conditional is
well behaved inside the prior box; the DS reference block is fitted with
``StudentTMixture.from_samples`` on draws obtained numerically from the
model's own DS conditional (grid importance sampling on ``log_prob``), i.e.
without needing ``sample_physical``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import moasarc
from moasarc.laps import ProductReference, StudentTMixture, run_laps_smc

from _pocomc_seed import seed_everything

gapmoe = pytest.importorskip("gapmoe")
pytest.importorskip("pocomc")

import jax.numpy as jnp
from gapmoe.priors.parameterized import ParameterizedGalaxyModel

_DS_BUMP_PC = 6000.0
_DS_BUMP_WIDTH_PC = 1500.0
_TE_TRUE = 50.0


class _SyntheticGalacticDensity:
    """JAX-compatible stand-in for an event-local histogram density.

    Deliberately simple, but with a genuine Gaussian preference in DS so the
    explicit-DS posterior has structure away from the prior-box edges.
    """

    distance = SimpleNamespace(
        distance_pc=np.asarray([2000.0, 4000.0, 6000.0, 8000.0])
    )

    def log_density(self, ml, dl, ds, mu_n, mu_e):
        return (
            -0.5 * ((ds - _DS_BUMP_PC) / _DS_BUMP_WIDTH_PC) ** 2
            - ml
            - 0.0001 * dl
            - 0.01 * jnp.hypot(mu_n, mu_e)
        )


def _synthetic_galaxy():
    density = _SyntheticGalacticDensity()
    selected_prior = SimpleNamespace(density=density, include_event_rate=False)

    def log_density(physical, *, magnitudes=None, context=None):
        del magnitudes, context
        return density.log_density(*physical)

    galaxy_state = SimpleNamespace(
        density=density,
        _selected_prior=selected_prior,
        _conditional_prior=selected_prior,
        log_density=log_density,
    )
    return ParameterizedGalaxyModel(
        galaxy_state,
        gapmoe.ParamType(lens="binary", parallax=True, distance="sample"),
    )


def _build_model():
    galaxy = _synthetic_galaxy()
    # ParamType(binary, parallax=True, distance="sample") names:
    # (t0, tE, u0, rho, piEN, piEE, DS) -- DS is now an ordinary parameter.
    assert "DS" in galaxy.names

    model = moasarc.Model()
    model.fixed("t0", 8000.0)
    model.fixed("u0", 0.1)
    model.fixed("rho", 0.005)
    model.fixed("piEN", 0.1)
    model.fixed("piEE", 0.05)
    model.param("tE", moasarc.Normal(_TE_TRUE, 10.0))
    model.param("DS", moasarc.Uniform(1000.0, 12000.0))

    @model.likelihood
    def pseudo_light_curve(tE):
        # Stand-in for a light-curve likelihood pinning the tier-D block;
        # deliberately independent of DS (the plan 2.2 regime).
        return -0.5 * ((tE - _TE_TRUE) / 2.0) ** 2

    model.galactic_prior(galaxy, context={"thS": 0.5, "vEarth": (28.0, -3.0)})
    return model


def _ds_conditional_draws(model, rng, n_draws=512):
    """Numerical draws from the DS conditional at the tier-D mode.

    Grid importance sampling on ``log_prob`` over DS at fixed tE: for a smoke
    test this replaces gapmoe's ``sample_physical``.
    """
    ds_grid = np.linspace(1200.0, 11800.0, 161)
    theta = np.column_stack([np.full(ds_grid.shape, _TE_TRUE), ds_grid])
    log_density = np.asarray(model.log_prob_batch(theta), dtype=float)
    assert np.all(np.isfinite(log_density))
    weights = np.exp(log_density - log_density.max())
    weights = weights / weights.sum()
    draws = rng.choice(ds_grid, size=n_draws, p=weights)
    # De-quantize within a grid cell so the fitted scale is not an artifact
    # of the grid spacing.
    spacing = ds_grid[1] - ds_grid[0]
    return draws + rng.uniform(-0.5 * spacing, 0.5 * spacing, size=n_draws)


def test_gapmoe_distance_sample_explicit_ds_runs_laps_smc():
    model = _build_model()
    assert model.param_names == ["tE", "DS"]

    # Smoke: finite at a reasonable point, and genuinely DS-dependent.
    probe = np.array([_TE_TRUE, _DS_BUMP_PC])
    assert np.isfinite(model.log_prob(probe))
    ds_scan = np.array(
        [model.log_prob(np.array([_TE_TRUE, ds])) for ds in (3000.0, 6000.0, 9000.0)]
    )
    assert np.all(np.isfinite(ds_scan))
    assert np.ptp(ds_scan) > 0.1
    components = model.log_prob_components(probe)
    assert "galactic_prior" in components

    rng = np.random.default_rng(21)
    ds_block = StudentTMixture.from_samples(
        _ds_conditional_draws(model, rng)[:, None], df=5.0, scales=(1.0, 3.0)
    )
    te_block = StudentTMixture(
        np.array([_TE_TRUE]),
        scales=(1.0, 3.0),
        df=5.0,
        base_scale=np.array([2.0]),
    )
    reference = ProductReference([([0], te_block), ([1], ds_block)])

    seed_everything(9)
    result = run_laps_smc(
        model,
        reference,
        n_total=128,
        n_evidence=0,
        progress=False,
        n_effective=32,
        n_active=16,
        n_steps=1,
        n_max_steps=2,
        precondition=False,
        random_state=9,
    )

    samples = result["samples"]
    weights = result["weights"]
    assert np.all(np.isfinite(result["log_target"]))
    assert weights.sum() == pytest.approx(1.0, abs=1.0e-8)
    ess = 1.0 / np.sum(weights**2)
    assert ess > 8.0
    assert "galactic_prior" in result["log_prob_components"]
    # The DS particles are genuine posterior draws: inside the box, with
    # nontrivial spread (plan 2.5: the hidden variable comes out for free).
    assert np.all((samples[:, 1] > 1000.0) & (samples[:, 1] < 12000.0))
    ds_mean = weights @ samples[:, 1]
    ds_std = np.sqrt(weights @ (samples[:, 1] - ds_mean) ** 2)
    assert ds_std > 10.0
