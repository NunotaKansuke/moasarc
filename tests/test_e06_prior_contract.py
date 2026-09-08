import math

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import moasarc


def test_lognormal_is_physical_normalized_and_log_chart_cancels_measure():
    prior = moasarc.LogNormal(1.0, 1.0)
    grid = np.linspace(-9.0, 9.0, 200_001)
    physical = np.exp(grid)
    density = np.exp(np.asarray(jax.vmap(prior.jax_log_prob)(jnp.asarray(physical))))
    assert np.trapezoid(density * physical, grid) == pytest.approx(1.0, abs=2e-7)
    chart = jax.vmap(lambda y: prior.jax_log_prob(jnp.exp(y)) + y)(jnp.asarray(grid))
    expected = -0.5 * grid**2 - 0.5 * math.log(2.0 * math.pi)
    np.testing.assert_allclose(np.asarray(chart), expected, rtol=0.0, atol=2e-5)


def test_lognormal_zero_flux_tail_is_proper_and_points_inward():
    prior = moasarc.LogNormal(1.0, 1.0)
    # Fixture likelihood at Fs -> 0 is the finite normalisation below; the
    # log-normal chart contribution supplies the required diverging tail.
    likelihood_limit = -3.256815599614015
    for y, expected in [(-20.0, -204.17575412869638), (-100.0, -5004.175754132819)]:
        target = prior.jax_log_prob(jnp.exp(y)) + y + likelihood_limit
        gradient = jax.grad(lambda x: prior.jax_log_prob(jnp.exp(x)) + x)(y)
        assert float(target) == pytest.approx(expected, abs=2e-5)
        assert float(gradient) == pytest.approx(-y, abs=2e-5)


def test_joint_gaussian_refuses_every_implicit_photometric_prior():
    data = moasarc.LightCurveData(np.arange(3.0), np.ones(3), np.ones(3), name="I")
    model = moasarc.BayesModel(data=data, microlensing=moasarc.MicrolensModel())
    model.photometry(reference="I")
    with pytest.raises(ValueError, match=r"Fs_I, Fb_I, log_k_I"):
        model.likelihood("gaussian")


def test_lognormal_invalid_support_has_no_nan_gradient():
    prior = moasarc.LogNormal(1.0, 1.0)
    assert np.isneginf(float(prior.jax_log_prob(jnp.asarray(0.0))))
    assert np.isfinite(float(jax.grad(prior.jax_log_prob)(jnp.asarray(0.0))))
