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


def test_pathfinder_recovers_gaussian_location_and_scale():
    model = _gaussian_model()
    result = model.inference.pathfinder(
        num_paths=2,
        num_draws=500,
        draws_per_path=500,
        num_elbo_draws=20,
        maxiter=100,
        init_scale=1.0,
        seed=31,
    )

    expected_mean = (1.5 / 0.3**2) / (1.0 + 1.0 / 0.3**2)
    expected_sd = np.sqrt(1.0 / (1.0 + 1.0 / 0.3**2))
    assert np.mean(result.samples["x"]) == pytest.approx(expected_mean, abs=0.05)
    assert np.std(result.samples["x"]) == pytest.approx(expected_sd, abs=0.04)
    assert result.sampler_positions.shape == (500, 1)
    assert result.covariance.shape == (1, 1)
    assert result.covariance[0, 0] == pytest.approx(expected_sd**2, abs=0.03)
    assert result.diagnostics["num_paths"] == 2
    assert result.diagnostics["importance_effective_sample_size"] > 100
    assert all(np.isfinite(path.elbo) for path in result.paths)


def test_single_pathfinder_returns_direct_gaussian_draws():
    model = _gaussian_model()
    target = model.compile()
    result = model.inference.pathfinder(
        target=target,
        num_paths=1,
        num_draws=12,
        draws_per_path=4,
        num_elbo_draws=3,
        maxiter=30,
        seed=9,
    )
    assert result.sampler_positions.shape == (12, 1)
    assert result.diagnostics["importance_resampling"] == "none_single_path"
    assert result.diagnostics["path_start_modes"] == ["center"]
    np.testing.assert_array_equal(result.paths[0].start, target.initial_position)


def test_pathfinder_verbose_reports_optimizer_and_elbo_progress(capsys):
    model = _gaussian_model()
    model.inference.pathfinder(
        num_paths=1, num_draws=8, draws_per_path=8, num_elbo_draws=2,
        maxiter=20, seed=3, verbose=True,
    )
    err = capsys.readouterr().err
    assert "[pathfinder] L-BFGS iter 1/20 logp=" in err
    assert "[pathfinder] ELBO point" in err
    assert "[pathfinder] evaluating draw pool (8 draws)" in err


def test_pathfinder_is_silent_by_default(capsys):
    model = _gaussian_model()
    model.inference.pathfinder(num_paths=1, num_draws=8, draws_per_path=8, maxiter=20, seed=3)
    assert "[pathfinder]" not in capsys.readouterr().err


def test_pathfinder_auto_uses_center_then_covariance_jitter():
    model = _gaussian_model()
    target = model.compile()
    result = model.inference.pathfinder(
        target=target,
        initial_covariance=np.asarray([4.0]),
        num_paths=3,
        num_draws=12,
        draws_per_path=4,
        num_elbo_draws=3,
        maxiter=30,
        init_scale=0.5,
        seed=9,
    )
    assert result.diagnostics["path_start_modes"] == [
        "center",
        "covariance_jitter",
        "covariance_jitter",
    ]
    np.testing.assert_array_equal(result.paths[0].start, target.initial_position)
    assert any(
        not np.array_equal(path.start, target.initial_position)
        for path in result.paths[1:]
    )


def test_pathfinder_accepts_an_optimization_result_as_start():
    model = _gaussian_model()
    target = model.compile()
    optimized = model.inference.optimize(target=target)
    result = model.inference.pathfinder(
        target=target,
        initial_position=optimized,
        num_paths=1,
        num_draws=8,
        draws_per_path=8,
        num_elbo_draws=3,
        maxiter=20,
        seed=9,
    )
    np.testing.assert_array_equal(result.paths[0].start, optimized.sampler_position)
    assert result.diagnostics["center_source"] == "optimization_result"
    assert result.diagnostics["path_start_modes"] == ["center"]


def test_pathfinder_can_request_all_path_jitter():
    model = _gaussian_model()
    target = model.compile()
    result = model.inference.pathfinder(
        target=target,
        initial_covariance=np.asarray([4.0]),
        start_strategy="jitter",
        num_paths=1,
        num_draws=8,
        draws_per_path=8,
        num_elbo_draws=3,
        maxiter=20,
        init_scale=0.5,
        seed=9,
    )
    assert result.diagnostics["path_start_modes"] == ["covariance_jitter"]
    assert not np.array_equal(result.paths[0].start, target.initial_position)


def test_pathfinder_reuses_target_and_accepts_fisher_covariance(monkeypatch):
    model = _gaussian_model()
    target = model.compile()

    class FisherLike:
        covariance = np.asarray([4.0])

    def compile_must_not_be_called(*args, **kwargs):
        raise AssertionError("Pathfinder recompiled an explicitly supplied target")

    monkeypatch.setattr(model, "compile", compile_must_not_be_called)
    result = model.inference.pathfinder(
        target=target,
        initial_covariance=FisherLike(),
        num_paths=1,
        num_draws=32,
        draws_per_path=32,
        num_elbo_draws=4,
        maxiter=20,
        init_scale=0.5,
        seed=17,
    )

    assert result.target is target
    assert result.diagnostics["target_reused"] is True
    assert result.diagnostics["initial_covariance_source"] == "argument"
    assert result.diagnostics["initial_covariance_eigenvalues"] == pytest.approx([4.0])
    assert result.diagnostics["finite_pool_count"] == 32
    assert np.all(np.isfinite(result.sampler_positions))


def test_pathfinder_config_accepts_covariance_mapping():
    config = moasarc.PathfinderConfig(initial_covariance={"covariance": [2.0]})
    assert config.initial_covariance.shape == (1,)
    assert config.initial_covariance[0] == pytest.approx(2.0)


def test_nuts_pathfinder_initializer_can_reuse_explicit_target(monkeypatch):
    model = _gaussian_model()
    target = model.compile()

    def compile_must_not_be_called(*args, **kwargs):
        raise AssertionError("NUTS Pathfinder initializer recompiled the target")

    monkeypatch.setattr(model, "compile", compile_must_not_be_called)
    result = model.inference.nuts(
        init="pathfinder",
        initializer_options={
            "target": target,
            "num_paths": 1,
            "num_draws": 8,
            "draws_per_path": 8,
            "num_elbo_draws": 3,
            "maxiter": 20,
            "seed": 8,
        },
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
    )
    assert result.initializer.target is target


def test_nuts_pathfinder_uses_optimizer_target_and_explicit_config(monkeypatch):
    model = _gaussian_model()
    mode = model.inference.optimize()

    def unexpected_compile(*args, **kwargs):
        pytest.fail("the optimizer already compiled the target")

    monkeypatch.setattr(model, "compile", unexpected_compile)
    result = model.inference.nuts(
        init="pathfinder",
        initializer_options={
            "initial_position": mode,
            "config": moasarc.PathfinderConfig(
                num_paths=1, num_draws=5, draws_per_path=8, num_elbo_draws=3,
            ),
        },
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    assert result.initializer.target is mode.target
    assert result.initializer.sampler_positions.shape == (5, 1)
    np.testing.assert_array_equal(result.initializer.paths[0].start, mode.sampler_position)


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


def test_nuts_chain_positions_preserve_pathfinder_dispersion():
    positions = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    actual = moasarc.hmc.NUTS._chain_initial_positions(positions, 2)
    np.testing.assert_array_equal(actual, positions)
    with pytest.raises(ValueError, match="one row per chain"):
        moasarc.hmc.NUTS._chain_initial_positions(positions, 3)


def test_pathfinder_initializes_distinct_nuts_chains():
    model = _gaussian_model()
    result = model.inference.nuts(
        init="pathfinder",
        initializer_options={
            "num_paths": 2,
            "draws_per_path": 8,
            "num_elbo_draws": 3,
            "maxiter": 30,
            "seed": 4,
        },
        num_warmup=3,
        num_samples=3,
        num_chains=2,
        progress_bar=False,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    assert result.samples["x"].shape == (2, 3)
    assert result.initializer.sampler_positions.shape == (2, 1)
    assert not np.array_equal(
        result.initializer.sampler_positions[0],
        result.initializer.sampler_positions[1],
    )
    assert np.asarray(result.adaptation["step_size"]).shape == (2,)
    assert result.diagnostics["initializer_metric"] == "pathfinder_covariance"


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
