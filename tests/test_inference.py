import numpy as np
import pytest

import jax.numpy as jnp

import moasarc


def _gaussian_model():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    return model


class _ResidualLikelihood:
    hmc_compatible = True
    required_parameters = ("x",)

    @staticmethod
    def jax_residuals(values):
        return jnp.asarray(
            [
                (values["x"] - 2.0) / 0.5,
                values["x"] - 1.0,
            ]
        )

    def jax_log_density(self, values):
        residuals = self.jax_residuals(values)
        return -0.5 * jnp.dot(residuals, residuals)


def test_inference_is_one_cached_model_namespace():
    model = _gaussian_model()
    assert model.inference is model.inference
    assert isinstance(model.inference, moasarc.Inference)
    assert model.nuts.__func__ is type(model).nuts


def test_optimize_finds_complete_posterior_mode():
    model = _gaussian_model()
    result = model.inference.optimize()

    expected = (1.5 / 0.3**2) / (1.0 + 1.0 / 0.3**2)
    assert result.success
    assert result.values["x"] == pytest.approx(expected, abs=1e-9)
    assert result.init_param == pytest.approx({"x": expected})
    assert np.linalg.norm(result.gradient) < 1e-7
    assert result.trajectory.shape[1] == 1


def test_optimize_reuses_an_explicit_target(monkeypatch):
    model = _gaussian_model()
    target = model.compile()

    def compile_must_not_be_called(*args, **kwargs):
        raise AssertionError("optimize recompiled an explicitly supplied target")

    monkeypatch.setattr(model, "compile", compile_must_not_be_called)
    result = model.inference.optimize(target=target, maxiter=20)
    assert result.target is target
    assert result.success


@pytest.mark.parametrize("method", ["trf", "lm"])
def test_least_squares_uses_residuals_and_not_prior(method):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(-20.0, 0.01))
    model.add_engine(_ResidualLikelihood())

    result = model.inference.least_squares(method=method)

    assert result.success
    assert result.values["x"] == pytest.approx(1.8, abs=1e-9)
    assert result.chi2 == pytest.approx(0.8, abs=1e-10)
    assert result.included_terms == ("_ResidualLikelihood",)


def test_least_squares_rejects_scalar_only_likelihood():
    model = _gaussian_model()
    with pytest.raises(TypeError, match="jax_residuals"):
        model.inference.least_squares()


def test_fisher_laplace_linear_residuals_and_svi_target():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0, 1))
    model.add_engine(_ResidualLikelihood())
    result = model.inference.fisher_laplace(initial_values={"x": -2}, num_draws=64, seed=3)
    assert isinstance(result, moasarc.FisherLaplaceResult)
    assert result.mode.values["x"] == pytest.approx(1.5)
    assert result.covariance[0, 0] == pytest.approx(1 / 6)
    assert result.samples["x"].shape == (64,)
    assert result.diagnostics["backend"] == "moasarc"
    assert result.diagnostics["curvature"] == "gauss_newton_with_prior"
    assert result.diagnostics["relative_width_change"] < 1e-8
    guide = model.inference.svi(init=result, num_steps=2, num_draws=8)
    assert guide.target is result.target
    assert guide.diagnostics["backend"] == "numpyro"
    assert guide.diagnostics["guide"] == "AutoMultivariateNormal"
    with pytest.raises(ValueError, match="different BayesModel"):
        _gaussian_model().inference.svi(init=result)


def test_native_svi_uses_driver_gradient(monkeypatch):
    from moasarc.native import NativeTarget

    target = NativeTarget(None, ("x",))
    def request(op, position, count):
        x, = np.asarray(position)
        if op == "X":
            return np.array([x])
        assert op == "G" and count == 2
        return np.array([-0.5 * (x - 2)**2, 2 - x])

    monkeypatch.setattr(target, "_request", request)
    result = target.svi(seed=17, num_draws=8)
    assert result.mean[0] == pytest.approx(2, abs=0.15)
    assert result.diagnostics["backend"] == "numpyro"
    np.testing.assert_allclose(result.samples["x"], result.sampler_positions[:, 0])


def test_fisher_laplace_rejects_scalar_only_likelihood():
    with pytest.raises(TypeError, match="fisher_laplace.*jax_residuals"):
        _gaussian_model().inference.fisher_laplace()


def test_nuts_accepts_optimizer_result_as_initializer():
    model = _gaussian_model()
    optimized = model.inference.optimize()
    result = model.inference.nuts(
        init=optimized,
        num_warmup=4,
        num_samples=4,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    assert result.samples["x"].shape == (1, 4)
    assert result.initializer is optimized
    assert result.diagnostics["initializer"] == "OptimizationResult"


def test_nuts_chain_positions_preserve_supplied_dispersion():
    positions = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    actual = moasarc.hmc.NUTS._chain_initial_positions(positions, 2)
    np.testing.assert_array_equal(actual, positions)
    with pytest.raises(ValueError, match="one row per chain"):
        moasarc.hmc.NUTS._chain_initial_positions(positions, 3)


def test_sampler_positions_require_a_precompiled_target():
    model = _gaussian_model()
    config = moasarc.hmc.NUTSConfig(
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        progress_bar=False,
        init_positions=np.asarray([0.0]),
    )
    with pytest.raises(TypeError, match="precompiled"):
        moasarc.hmc.NUTS(model, config=config).run()


def test_full_rank_svi_learns_correlated_gaussian_and_seeds_nuts():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    for name in ("x", "y"):
        model.prior(name, moasarc.Flat())
    expected = np.array([[1.3, 0.65], [0.65, 0.8]])
    precision = jnp.asarray(np.linalg.inv(expected))
    mean = np.array([0.45, -0.4])

    @model.likelihood
    def likelihood(x, y):
        delta = jnp.stack([x, y]) - mean
        return -0.5 * delta @ precision @ delta

    target = model.compile()
    result = model.inference.svi(target=target, seed=17, num_draws=20)
    np.testing.assert_allclose(result.mean, mean, atol=0.025)
    np.testing.assert_allclose(result.covariance, expected, atol=0.04)
    assert result.diagnostics["elbo_improvement"] > 0
    sampled = model.inference.nuts(target=target, init=result, num_warmup=4,
                                   num_samples=3, num_chains=1, max_retries=0,
                                   progress_bar=False)
    assert sampled.initializer is result
    assert sampled.diagnostics["initializer_metric"] == "svi_covariance"
