from __future__ import annotations

import numpy as np
import pytest

import moasarc


def _correlated_gaussian_target():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 2.0))
    model.prior("y", moasarc.Normal(1.0, 3.0))

    @model.likelihood
    def likelihood(x, y):
        return -0.5 * ((x + 2.0 * y - 1.0) / 0.4) ** 2

    return model.compile()


def test_fisher_estimate_matches_analytic_sampler_coordinate_information():
    target = _correlated_gaussian_target()
    estimate = moasarc.estimate_fisher_covariance(
        target,
        config=moasarc.FisherMetricConfig(
            relative_eigenvalue_floor=0.0,
            absolute_eigenvalue_floor=1e-14,
            max_condition_number=1e15,
        ),
    )

    physical_information = np.diag([1.0 / 2.0**2, 1.0 / 3.0**2])
    direction = np.asarray([1.0, 2.0])
    physical_information += np.outer(direction, direction) / 0.4**2
    scale = np.diag([2.0, 3.0])
    expected_information = scale @ physical_information @ scale

    assert estimate.coordinate_names == ("z_x", "z_y")
    np.testing.assert_allclose(
        estimate.observed_information,
        expected_information,
        rtol=0.0,
        atol=2e-10,
    )
    np.testing.assert_allclose(
        estimate.covariance @ estimate.precision,
        np.eye(2),
        rtol=0.0,
        atol=2e-10,
    )
    np.testing.assert_allclose(
        estimate.as_inverse_mass_matrix(dense_mass=True),
        estimate.covariance,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        estimate.as_inverse_mass_matrix(dense_mass=False),
        1.0 / np.diag(estimate.precision),
        rtol=0.0,
        atol=0.0,
    )


def test_fisher_finite_difference_uses_the_supported_first_gradient():
    target = _correlated_gaussian_target()
    estimate = moasarc.estimate_fisher_covariance(
        target,
        config=moasarc.FisherMetricConfig(
            derivative_method="finite_difference",
            finite_difference_step=1e-5,
            relative_eigenvalue_floor=0.0,
            absolute_eigenvalue_floor=1e-14,
            max_condition_number=1e15,
        ),
    )
    assert estimate.method == "finite_difference_gradient_hessian"
    assert estimate.derivative_step == pytest.approx(1e-5)
    np.testing.assert_allclose(estimate.used_derivative_steps, 1e-5)
    assert estimate.fallback_reason is None
    assert np.isfinite(estimate.covariance).all()


def test_fisher_estimate_regularizes_an_indefinite_local_hessian():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Flat())

    @model.likelihood
    def locally_convex_in_log_density(x):
        return 0.5 * x**2

    estimate = moasarc.estimate_fisher_covariance(
        model.compile(),
        config=moasarc.FisherMetricConfig(
            relative_eigenvalue_floor=1e-4,
            absolute_eigenvalue_floor=1e-8,
            max_condition_number=1e4,
        ),
    )

    assert estimate.raw_eigenvalues[0] < 0.0
    assert estimate.clipped_eigenvalue_count == 1
    assert estimate.regularized_eigenvalues[0] == pytest.approx(
        estimate.eigenvalue_floor
    )
    assert np.all(np.isfinite(estimate.covariance))
    assert estimate.as_inverse_mass_matrix(dense_mass=False)[0] > 0.0


@pytest.mark.parametrize("dense_mass", [False, True])
def test_nuts_can_use_fisher_metric_as_an_optional_initial_metric(dense_mass):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 2.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.0) / 0.4) ** 2

    result = model.nuts(
        init_param={"x": 0.5},
        num_warmup=8,
        num_samples=8,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        dense_mass=dense_mass,
        fisher_metric=moasarc.FisherMetricConfig(),
    )

    initial_metric = result.adaptation["initial_metric"]
    assert initial_metric["method"] == "autodiff_observed_hessian"
    assert initial_metric["coordinate_names"] == ["z_x"]
    expected_shape = (1, 1) if dense_mass else (1,)
    assert np.asarray(initial_metric["inverse_mass_matrix"]).shape == expected_shape
    assert result.samples["x"].shape == (1, 8)


def test_fisher_metric_and_explicit_metric_are_mutually_exclusive():
    with pytest.raises(ValueError, match="either inverse_mass_matrix or fisher_metric"):
        moasarc.hmc.NUTSConfig(
            inverse_mass_matrix=np.ones(1),
            fisher_metric=moasarc.FisherMetricConfig(),
        )


def test_affine_preconditioner_round_trip_and_metric_mapping():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3))
    cov = a @ a.T + 3 * np.eye(3)
    centre = rng.normal(size=3)
    for metric in (cov, np.diag(cov)):
        pre = moasarc.hmc.AffinePreconditioner.from_inverse_mass_matrix(centre, metric)
        z = rng.normal(size=(2, 4, 3))
        np.testing.assert_allclose(pre.to_z(pre.to_w(z)), z, atol=1e-12)
        expected = metric if metric.ndim == 2 else np.diag(metric)
        np.testing.assert_allclose(pre.inverse_mass_in_z(np.ones(3)), expected, atol=1e-12)


def _badly_scaled_target():
    # Posterior width ~1e-4 along x, correlated with an O(1) y: the regime in
    # which NumPyro's absolute 1e-3 mass shrinkage swamps the adapted metric.
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Flat())
    model.prior("y", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x, y):
        return -0.5 * ((x - 1e-4 * y) / 1e-5) ** 2

    return model


@pytest.mark.parametrize("dense_mass", [False, True])
def test_precondition_keeps_the_step_size_of_a_badly_scaled_target(dense_mass):
    model = _badly_scaled_target()
    common = dict(
        init_param={"x": 0.0, "y": 0.0}, num_warmup=300, num_samples=300,
        num_chains=1, progress_bar=False, max_retries=0, dense_mass=dense_mass,
        fisher_metric=moasarc.FisherMetricConfig(), seed=3,
    )
    plain = model.nuts(**common)
    whitened = model.nuts(precondition=True, **common)

    assert "preconditioner" in whitened.adaptation
    assert whitened.adaptation["step_size"] > 10 * plain.adaptation["step_size"]
    assert np.mean(whitened.extra_fields["num_steps"]) < 8
    y = whitened.samples["y"].ravel()
    x = whitened.samples["x"].ravel()
    assert abs(np.std(y) - 1.0) < 0.25
    np.testing.assert_allclose(np.std(x - 1e-4 * y), 1e-5, rtol=0.3)


def test_precondition_requires_an_initial_metric():
    with pytest.raises(ValueError, match="needs an initial metric"):
        moasarc.hmc.NUTSConfig(precondition=True)


def test_fisher_regularization_does_not_squash_o1_directions_of_a_stiff_target():
    # Raw condition number ~1e10 exceeds max_condition_number=1e8; the clip
    # must act on the Jacobi-scaled spectrum, leaving var(y) ~ 1 intact.
    estimate = moasarc.estimate_fisher_covariance(
        _badly_scaled_target().compile(),
        position=np.zeros(2),
    )
    assert estimate.clipped_eigenvalue_count == 0
    names = list(estimate.coordinate_names)
    assert estimate.covariance[names.index("z_y"), names.index("z_y")] == pytest.approx(1.0, rel=1e-6)


def test_fisher_absolute_negative_curvature_keeps_its_scale():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Flat())

    @model.likelihood
    def locally_convex_in_log_density(x):
        return 0.5 * (x / 0.01) ** 2

    estimate = moasarc.estimate_fisher_covariance(
        model.compile(), config=moasarc.FisherMetricConfig(negative_curvature="absolute")
    )
    assert estimate.covariance[0, 0] == pytest.approx(1e-4, rel=1e-6)


def test_fisher_finite_difference_steps_follow_the_local_width():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Flat())

    @model.likelihood
    def quartic(x):
        # Width 1e-5 at x=0 but strongly non-quadratic beyond ~1e-4: a 1e-4
        # stencil would see the quartic, a width-scaled one does not.
        return -0.5 * (x / 1e-5) ** 2 - (x / 1e-4) ** 4

    estimate = moasarc.estimate_fisher_covariance(
        model.compile(),
        position=np.zeros(1),
        config=moasarc.FisherMetricConfig(derivative_method="finite_difference"),
    )
    assert estimate.used_derivative_steps[0] == pytest.approx(1e-7, rel=0.05)
    assert estimate.covariance[0, 0] == pytest.approx(1e-10, rel=1e-4)
