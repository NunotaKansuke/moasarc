"""P5-1: ``IndependentPriorReference``, the "no LAPS fitting at all" baseline
reference needed for Method A ("standard pocoMC directly from the scientific
prior", ``.note/PSK-LAPS_implementation_plan.md`` section P5).

Confirms it reconstructs exactly the optimizer-space density
``moasarc.Model`` itself would assign a coordinate registered via
``model.param(name, prior)`` (no custom transform): flat over
``[lower, upper]`` for a ``Uniform`` prior (identity transform), and flat
over ``[log(lower), log(upper))]`` for a ``LogUniform`` prior (its default
log transform) -- checked directly against a real ``moasarc.Model``'s own
``log_prob`` on prior-only (no likelihood) models, not just against the
formula in isolation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import moasarc
from moasarc.laps.reference import IndependentPriorReference


def test_rejects_empty_and_unsupported_priors():
    with pytest.raises(ValueError):
        IndependentPriorReference({})
    with pytest.raises(ValueError):
        IndependentPriorReference({"x": moasarc.Normal(0.0, 1.0)})
    with pytest.raises(ValueError):
        IndependentPriorReference({"x": moasarc.Flat(-1.0, 1.0)})


def test_uniform_prior_matches_a_real_model_exactly():
    model = moasarc.Model()
    model.param("a", moasarc.Uniform(-2.0, 5.0))
    model.param("b", moasarc.Uniform(0.0, 1.0))
    reference = IndependentPriorReference(
        {"a": moasarc.Uniform(-2.0, 5.0), "b": moasarc.Uniform(0.0, 1.0)}
    )
    assert reference.dim == 2

    rng = np.random.default_rng(0)
    u = rng.uniform([-3.0, -0.5], [6.0, 1.5], size=(500, 2))
    expected = np.array([model.log_prob(row) for row in u])
    actual = reference.log_prob(u)
    np.testing.assert_allclose(actual, expected)


def test_log_uniform_prior_is_flat_in_optimizer_space_and_matches_the_model():
    model = moasarc.Model()
    model.param("rho", moasarc.LogUniform(1.0e-3, 1.0e-1))
    reference = IndependentPriorReference({"rho": moasarc.LogUniform(1.0e-3, 1.0e-1)})

    lo, hi = math.log(1.0e-3), math.log(1.0e-1)
    u = np.linspace(lo - 0.5, hi + 0.5, 200)[:, None]
    expected = np.array([model.log_prob(row) for row in u])
    actual = reference.log_prob(u)
    np.testing.assert_allclose(actual, expected)

    # Flat in optimizer space: every in-bounds point has the same density.
    inside = actual[np.isfinite(actual)]
    assert np.allclose(inside, inside[0])
    assert inside.size > 0


def test_sample_stays_within_bounds_and_column_order_matches_input_order():
    reference = IndependentPriorReference(
        [
            ("rho", moasarc.LogUniform(1.0e-3, 1.0e-1)),
            ("alpha", moasarc.Uniform(-1.0, 1.0)),
        ]
    )
    draws = reference.sample(2000, rng=np.random.default_rng(1))
    assert draws.shape == (2000, 2)
    assert np.all((draws[:, 0] >= math.log(1.0e-3)) & (draws[:, 0] <= math.log(1.0e-1)))
    assert np.all((draws[:, 1] >= -1.0) & (draws[:, 1] <= 1.0))
    assert np.all(np.isfinite(reference.log_prob(draws)))


def test_mixed_multi_coordinate_model_matches_end_to_end():
    priors = {
        "t0": moasarc.Uniform(-0.3, 0.3),
        "tE": moasarc.Uniform(26.0, 35.0),
        "rho": moasarc.LogUniform(0.0012, 0.0025),
        "q": moasarc.LogUniform(0.0006, 0.0016),
    }
    model = moasarc.Model()
    for name, prior in priors.items():
        model.param(name, prior)
    reference = IndependentPriorReference(priors)

    rng = np.random.default_rng(3)
    theta = np.stack(
        [
            rng.uniform(-0.4, 0.4, 100),
            rng.uniform(20.0, 40.0, 100),
            rng.uniform(math.log(0.0005), math.log(0.005), 100),
            rng.uniform(math.log(0.0003), math.log(0.003), 100),
        ],
        axis=1,
    )
    expected = np.array([model.log_prob(row) for row in theta])
    actual = reference.log_prob(theta)
    np.testing.assert_allclose(actual, expected)
    assert np.any(np.isfinite(expected)) and np.any(~np.isfinite(expected))
