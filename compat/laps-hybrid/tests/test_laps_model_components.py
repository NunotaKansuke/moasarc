"""Model.log_prob_components must reproduce log_prob bit-exactly."""

import math

import numpy as np
import pytest

import moasarc


def _reparam_model():
    """Plain multi-parameter model with a reparameterization and a prior term."""
    model = moasarc.Model()
    model.param("scale", moasarc.LogUniform(1.0, 100.0))
    block = model.reparam(("x", "y"))
    block.param("radius", moasarc.Uniform(0.1, 2.0))
    block.param("angle", moasarc.Uniform(-math.pi, math.pi))

    @block.transform
    def polar(radius, angle):
        return {"x": radius * math.cos(angle), "y": radius * math.sin(angle)}

    @block.log_jacobian
    def polar_jacobian(radius, angle):
        del angle
        return math.log(radius)

    @model.prior
    def centered(x, y, **_):
        return -0.5 * (x * x + y * y)

    return model


def _guard_model():
    """Model with a guard and a likelihood component."""

    class Engine:
        def log_likelihood(self, values):
            return -0.5 * values["x"] ** 2

    model = moasarc.Model(engine=Engine())
    model.param("x", moasarc.Uniform(-2.0, 2.0))

    @model.guard
    def positive(x):
        return x > 0.0

    return model


class _FakeGapmoe:
    names = ("tE", "piEN")

    def log_density(self, theta, *, context=None):
        return -sum(value * value for value in theta) * context["scale"]

    def is_valid(self, theta, *, context=None):
        return theta[0] > 5.0


def _galactic_model():
    """Model with a galactic prior term (priority 20) plus a likelihood term."""
    model = moasarc.Model()
    model.param("tE", moasarc.Uniform(1.0, 100.0))
    model.param("piEN", moasarc.Uniform(-1.0, 1.0))
    model.galactic_prior(_FakeGapmoe(), context={"scale": 2.0})

    @model.likelihood
    def gaussian(piEN, **_):
        return -0.5 * piEN * piEN

    return model


def _random_thetas(model, rng, count=8):
    """Sample coordinates spanning inside and well outside the bounds."""
    bounds = model.optimizer_bounds
    rows = []
    for _ in range(count):
        row = []
        for low, high in bounds:
            span = high - low
            row.append(low + rng.uniform(-0.5, 1.5) * span)
        rows.append(row)
    return rows


@pytest.mark.parametrize(
    "factory", [_reparam_model, _guard_model, _galactic_model]
)
def test_components_total_matches_log_prob_bit_exactly(factory):
    model = factory()
    rng = np.random.default_rng(20260718)
    for theta in _random_thetas(model, rng):
        components = model.log_prob_components(theta)
        expected = model.log_prob(theta)
        # Exact float equality: both paths run the identical accumulation.
        assert components["total"] == expected or (
            math.isnan(components["total"]) and math.isnan(expected)
        )
        assert components["prior_and_jacobian"] == components["prior_and_jacobian"]
        # In the finite case the recorded pieces fold back to the total when
        # combined in insertion order (same order the accumulator used).
        if math.isfinite(expected):
            running = 0.0
            for key, value in components.items():
                if key == "total":
                    continue
                running += value
            assert running == expected


def test_early_exit_returns_only_the_two_required_keys():
    model = _guard_model()
    # Guard rejection: x <= 0 is inside the prior bounds but rejected.
    rejected = model.log_prob_components([-1.0])
    assert set(rejected) == {"prior_and_jacobian", "total"}
    assert rejected["total"] == float("-inf")
    assert rejected["prior_and_jacobian"] == float("-inf")
    assert model.log_prob([-1.0]) == float("-inf")

    # Out-of-bounds prior rejection behaves identically.
    out_of_bounds = model.log_prob_components([5.0])
    assert set(out_of_bounds) == {"prior_and_jacobian", "total"}
    assert out_of_bounds["total"] == float("-inf")


def test_mid_loop_minus_inf_records_offending_term_and_stops():
    calls = []

    model = moasarc.Model()
    model.param("tE", moasarc.Uniform(1.0, 100.0))
    model.param("piEN", moasarc.Uniform(-1.0, 1.0))
    model.galactic_prior(_FakeGapmoe(), context={"scale": 2.0})  # priority 20

    @model.likelihood  # priority 100, runs after the galactic term
    def gaussian(piEN, **_):
        calls.append(piEN)
        return -0.5 * piEN * piEN

    # tE = 2.0 fails _FakeGapmoe.is_valid (requires tE > 5), so the galactic
    # term contributes -inf and the likelihood must never run.
    components = model.log_prob_components([2.0, 0.1])
    assert components["total"] == float("-inf")
    assert components["galactic_prior"] == float("-inf")
    assert "likelihood" not in components
    assert calls == []
    assert set(components) == {"prior_and_jacobian", "galactic_prior", "total"}
    assert model.log_prob([2.0, 0.1]) == float("-inf")


def test_finite_case_lists_every_term_label():
    model = _galactic_model()
    theta = [10.0, 0.1]
    components = model.log_prob_components(theta)
    assert math.isfinite(components["total"])
    assert set(components) == {
        "prior_and_jacobian",
        "galactic_prior",
        "likelihood",
        "total",
    }
    assert components["likelihood"] == -0.5 * 0.1 * 0.1
    assert components["total"] == model.log_prob(theta)
