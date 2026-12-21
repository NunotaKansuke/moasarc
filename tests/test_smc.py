from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.scipy.special import betaln, logsumexp
import numpy as np
import pytest
from scipy.special import betainc, ndtr

import moasarc


def test_smc_reuses_corrected_branch_nuts_and_recovers_unequal_modes(tmp_path):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Flat()).prior("y", moasarc.Flat())
    centres = jnp.array([-3.0, 3.0])
    x_scale = jnp.array([0.45, 0.65])
    bends = jnp.array([0.85, -0.6])
    mass = jnp.array([0.23, 0.77])

    @model.factor
    def log_target(x, y):
        dx = x - centres
        dy = (y - bends * dx**2) / 0.45
        components = (
            -0.5 * ((dx / x_scale)**2 + dy**2)
            - jnp.log(2 * jnp.pi * x_scale * 0.45) + jnp.log(mass)
        )
        return logsumexp(components) + jnp.log(3.0)

    def cadence_proposal(target):
        def approximate(z):
            return target.log_density(z) + 0.65 * jnp.tanh(z[0]) + 0.22 * z[1]

        return SimpleNamespace(log_density=jax.jit(approximate), value_and_grad=jax.jit(jax.value_and_grad(approximate))), {
            "mode": "interpolated",
        }

    model.cadence_proposal = cadence_proposal
    target = model.compile(initial_values={"x": -3., "y": 0.})
    branches = [model.inference.nuts(
        target=target, init_positions=np.array([start, 0.]),
        num_chains=1, num_warmup=64, num_samples=64, max_tree_depth=6,
        chain_method="sequential", progress_bar=False, seed=600 + i,
    ) for i, start in enumerate((-3., 3.))]

    result = model.smc(
        branch_results=branches, num_particles=256, posterior_sweeps=2,
        flow_steps=100, max_tree_depth=6, resample_threshold=0.9,
        seed=1387, progress_bar=False, output_dir=tmp_path,
    )
    right = np.dot(mass, ndtr(centres / x_scale))
    assert all(reused is fit for reused, fit in zip(result.branch_results, branches, strict=True))
    np.testing.assert_allclose(result.weights.sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(result.weights[result.samples["x"] > 0].sum(), right, atol=0.09)
    np.testing.assert_allclose(result.log_evidence, np.log(3.0), atol=0.23)
    assert result.sampler_positions.shape == (512, 2)
    assert len(result.pilots) == 2
    assert all(pilot["step_size"] > 0 for pilot in result.pilots)
    assert all("reference_holdout_nll" in pilot["reference"] for pilot in result.pilots)
    assert all(pilot["cadence"]["mode"] == "interpolated" for pilot in result.pilots)
    assert all(pilot["reference"]["kind"] == "flow" for pilot in result.pilots)
    assert sum(stage.correction_rejections for stage in result.stages) > 0
    assert all(stage.nuts_transitions == 512 for stage in result.stages if stage.nuts_transitions)
    assert any(stage.resampled and stage.beta < 1.0 for stage in result.stages)
    assert all(bool(stage.nuts_transitions) == (stage.resampled or stage.beta == 1.0)
               for stage in result.stages)
    assert result.stages[-1].beta == 1.0
    assert (tmp_path / "smc_particles.npz").is_file()
    assert (tmp_path / "smc_posterior.npz").is_file()


def test_smc_accounts_for_reference_mass_outside_target_support(monkeypatch):
    from numpyro.distributions import MultivariateNormal
    from moasarc import _smc_reference

    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))
    model.guard(lambda x: x > 0)

    def unrestricted_reference(draws, inverse_mass, key, *, num_steps):
        return MultivariateNormal(jnp.zeros(1), jnp.eye(1)), {}

    monkeypatch.setattr(_smc_reference, "fit_reference", unrestricted_reference)
    result = model.smc(
        {"x": 0.5}, num_particles=128, num_warmup=32, pilot_samples=16, posterior_sweeps=1,
        max_tree_depth=5, seed=328, progress_bar=False,
    )
    assert 0 < result.diagnostics["initial_support_particles"] < 128
    assert np.all(result.samples["x"] > 0)
    np.testing.assert_allclose(result.log_evidence, -np.log(2), atol=0.23)


def test_smc_uses_standard_branch_nuts_settings_on_a_bounded_target(tmp_path):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("phi_piE", moasarc.Uniform(0.0, 1.0))
    a = jnp.array([4.0, 26.0])
    b = jnp.array([26.0, 4.0])
    mass = jnp.array([0.24, 0.76])

    @model.factor
    def log_target(phi_piE):
        return logsumexp(
            jnp.log(mass) - betaln(a, b) + (a - 1) * jnp.log(phi_piE)
            + (b - 1) * jnp.log1p(-phi_piE)
        ) + jnp.log(2.0)

    left = model.inference.optimize(initial_values={"phi_piE": 0.15})
    result = model.inference.smc(
        starts=[left, {"phi_piE": 0.85}],
        nuts_config=moasarc.hmc.NUTSConfig(
            num_chains=2, num_warmup=36, num_samples=28, max_tree_depth=5,
            initialization="local", cadence="off", seed=873, progress_bar=False,
            potential_evaluation="inline",
        ),
        config=moasarc.SMCConfig(
            num_particles=192, posterior_sweeps=1, flow_steps=70,
            max_tree_depth=5, seed=3291, progress_bar=False, output_dir=tmp_path,
        ),
    )

    expected = np.dot(mass, 1.0 - betainc(a, b, 0.5))
    np.testing.assert_allclose(result.weights[result.samples["phi_piE"] > 0.5].sum(), expected, atol=0.09)
    np.testing.assert_allclose(result.log_evidence, np.log(2.0), atol=0.20)
    assert [(row["branch_index"], row["chain_index"]) for row in result.pilots] == [
        (0, 0), (0, 1), (1, 0), (1, 1),
    ]
    first, second = result.branch_results
    assert first.attempts[0].target is second.attempts[0].target is left.target
    assert first.sampler_positions.shape == second.sampler_positions.shape == (2, 28, 1)
    assert all(fit.diagnostics["initialization"] for fit in result.branch_results)
    assert (tmp_path / "pilot-0" / "production" / "samples.npz").is_file()
    assert (tmp_path / "pilot-1" / "production" / "samples.npz").is_file()


def test_smc_checks_conflicting_branch_inputs_before_sampling():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    with pytest.raises(TypeError, match="through starts"):
        model.inference.smc(nuts_config=moasarc.hmc.NUTSConfig(init_param={"x": 0.0}))
    with pytest.raises(TypeError, match="only used when fitting branches from starts"):
        model.inference.smc(branch_results=[], nuts_config=moasarc.hmc.NUTSConfig())


def test_smc_treats_a_jax_vector_as_one_start(monkeypatch):
    from moasarc import smc

    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0)).prior("y", moasarc.Normal(0.0, 1.0))
    target = model.compile()

    def record_starts(compiled, starts, config, **kwargs):
        assert compiled is target
        return np.asarray(starts)

    monkeypatch.setattr(smc, "run_smc", record_starts)
    positions = model.smc(starts=jnp.asarray([0.1, 0.2]), target=target)
    np.testing.assert_allclose(positions, [[0.1, 0.2]])
