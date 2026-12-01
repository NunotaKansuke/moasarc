import numpy as np
import pytest

import moasarc
from moasarc.laps import StudentTMixture


def _build_model():
    model = moasarc.Model()
    model.param("x", moasarc.Normal(2.0, 1.0))
    model.param("y", moasarc.Normal(-1.0, 1.0))
    return model


def _fit_center(model):
    result = moasarc.optimize.DifferentialEvolution(
        population_size=32, max_iterations=200, seed=1
    ).maximize(model)
    return np.asarray(result.position, dtype=float)


def test_sample_shape_and_center_recovery():
    model = _build_model()
    center = _fit_center(model)
    reference = StudentTMixture(center, scales=(1.0, 3.0, 10.0), df=5.0)

    assert reference.dim == model.n_params()

    rng = np.random.default_rng(0)
    samples = reference.sample(20_000, rng=rng)
    assert samples.shape == (20_000, model.n_params())

    log_probs = reference.log_prob(samples)
    assert log_probs.shape == (20_000,)
    assert np.isfinite(log_probs).all()

    # Mixture is centered on `center`; a Monte Carlo mean should land close,
    # allowing for the heavy tail contributed by the cover component.
    assert samples.mean(axis=0) == pytest.approx(center, abs=0.5)


def test_cover_component_prevents_support_holes():
    model = _build_model()
    center = _fit_center(model)
    reference = StudentTMixture(center, scales=(1.0, 3.0, 10.0), df=5.0, cover_weight=0.05)

    far = center + 1.0e6
    log_prob_far = reference.log_prob(far.reshape(1, -1))
    assert np.isfinite(log_prob_far).all()

    rng = np.random.default_rng(2)
    far_points = center + rng.uniform(-1.0e5, 1.0e5, size=(25, model.n_params()))
    log_probs = reference.log_prob(far_points)
    assert log_probs.shape == (25,)
    assert np.isfinite(log_probs).all()
    assert (log_probs > -np.inf).all()


def test_rejects_bad_constructor_arguments():
    center = np.zeros(2)
    with pytest.raises(ValueError):
        StudentTMixture(center, scales=())
    with pytest.raises(ValueError):
        StudentTMixture(center, cover_weight=0.0)
    with pytest.raises(ValueError):
        StudentTMixture(center, cover_weight=1.0)
    with pytest.raises(ValueError):
        StudentTMixture(center, scales=(1.0, 2.0), weights=(1.0,))
