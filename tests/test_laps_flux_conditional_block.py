"""``flux_conditional_block`` (H2-2): an automated reference block for the
explicit ``log(theta*)`` coordinate, built from the model's own
flux-conditional pushforward (``Model.theta_star_pushforward``, H2-1).

This automates the hand-tuned x-block scale used in
``tests/test_laps_theta_star_explicit.py``'s V1 test (see the comment there:
"mirrors the relation scatter (what H2-2's FluxConditionalBlock
automates)"). We reuse that module's ``_build_model``/``_dataset`` helpers
and true-value constants rather than duplicating the fake-Galactic-provider
setup.
"""

import math

import numpy as np
import pytest

import moasarc
from moasarc.laps.reference import flux_conditional_block

from _pocomc_seed import seed_everything
from test_laps_theta_star_explicit import _build_model, _dataset, _TRUE_SLOPE

jnp = pytest.importorskip("jax.numpy")


def test_flux_conditional_block_is_1d_with_consistent_sample_and_log_prob():
    data = _dataset(True)
    model = _build_model("explicit", flux_mode="marginalize", data=data)
    theta = [0.2, math.log(0.1)]

    block = flux_conditional_block(model, theta)

    assert block.dim == 1

    rng = np.random.default_rng(0)
    samples = block.sample(4000, rng=rng)
    assert samples.shape == (4000, 1)

    log_probs = block.log_prob(samples)
    assert log_probs.shape == (4000,)
    assert np.all(np.isfinite(log_probs))

    # The block's scale should reflect both the relation scatter and the
    # flux-conditional spread of the relation center captured by the
    # pushforward, up to the tunable widen factor (default 1.5) plus fitting
    # noise: within a factor ~2-3 of the moments computed directly from the
    # pushforward hook.
    pushforward = model.theta_star_pushforward(theta)
    flux_spread = float(np.std(pushforward["log_centers"]))
    relation_scatter = float(np.sqrt(np.mean(np.square(pushforward["log_sigmas"]))))
    implied_scale = math.sqrt(flux_spread**2 + relation_scatter**2)

    # A robust (percentile-based) scale estimate rather than the raw sample
    # std: the mixture's rare (5% weight), deliberately huge cover component
    # (guardrails' cover convention) inflates the raw variance by design
    # without reflecting the "central" scale we want to compare here.
    p16, p84 = np.percentile(samples, [16.0, 84.0])
    empirical_scale = float((p84 - p16) / 2.0)
    ratio = empirical_scale / implied_scale
    assert 1.0 / 3.0 <= ratio <= 3.0

    # Cover component guarantees support far from the fitted center.
    center = float(np.mean(samples))
    far_points = np.asarray([[center + 50.0], [center - 50.0]])
    far_log_probs = block.log_prob(far_points)
    assert np.all(np.isfinite(far_log_probs))


def test_flux_conditional_block_widen_scales_up_the_fit():
    data = _dataset(True)
    model = _build_model("explicit", flux_mode="marginalize", data=data)
    theta = [0.2, math.log(0.1)]

    narrow = flux_conditional_block(model, theta, widen=1.0)
    wide = flux_conditional_block(model, theta, widen=3.0)

    rng = np.random.default_rng(1)
    narrow_std = float(np.std(narrow.sample(20000, rng=rng)))
    wide_std = float(np.std(wide.sample(20000, rng=rng)))

    # widen=3.0 should produce an empirically wider spread than widen=1.0;
    # loose bound since both are stochastic fits sharing the same draws.
    assert wide_std > narrow_std


def test_flux_conditional_block_end_to_end_matches_quadrature_v1():
    """ProductReference(y-block, flux_conditional_block) reproduces the V1
    slope-marginal posterior agreement between quadrature and explicit modes,
    with the x-block built automatically instead of hand-tuned."""
    pytest.importorskip("pocomc")
    from moasarc.laps import ProductReference, StudentTMixture, run_laps_smc

    data = _dataset(True)
    quadrature = _build_model("quadrature", flux_mode="marginalize", data=data)
    explicit = _build_model("explicit", flux_mode="marginalize", data=data)

    x0 = math.log(0.1)
    y_block = StudentTMixture(
        np.asarray([_TRUE_SLOPE]),
        scales=(1.0, 3.0),
        base_scale=np.asarray([0.05]),
        df=5.0,
    )
    quadrature_reference = StudentTMixture(
        np.asarray([_TRUE_SLOPE]),
        scales=(1.0, 3.0),
        base_scale=np.asarray([0.05]),
        df=5.0,
    )
    x_block = flux_conditional_block(explicit, [_TRUE_SLOPE, x0])
    explicit_reference = ProductReference([([0], y_block), ([1], x_block)])

    settings = dict(
        n_total=1024,
        n_evidence=0,
        progress=False,
        n_effective=256,
        n_active=128,
        precondition=False,
    )
    seed_everything(23)
    result_q = run_laps_smc(
        quadrature, quadrature_reference, random_state=23, **settings
    )
    seed_everything(24)
    result_e = run_laps_smc(
        explicit, explicit_reference, random_state=24, **settings
    )

    def moments(result, column):
        samples = result["samples"][:, column]
        weights = result["weights"]
        mean = float(weights @ samples)
        std = math.sqrt(float(weights @ (samples - mean) ** 2))
        return mean, std

    mean_q, std_q = moments(result_q, 0)
    mean_e, std_e = moments(result_e, 0)

    assert np.isfinite(result_q["log_target"]).all()
    assert np.isfinite(result_e["log_target"]).all()
    # Same loose MC tolerances as test_v1_marginal_invariance_between_...
    assert mean_e == pytest.approx(mean_q, abs=4.0 * std_q / math.sqrt(50.0))
    assert std_e == pytest.approx(std_q, rel=0.5)


def test_flux_conditional_block_requires_theta_star_configured():
    def _linear_curve(times, values):
        return 1.0 + values["slope"] * np.asarray(times)

    model = moasarc.Model(light_curve=_linear_curve, data=_dataset(False))
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.likelihood("gaussian", flux="fit")
    # No model.theta_star(...) call.

    with pytest.raises(ValueError, match="theta_star"):
        flux_conditional_block(model, [0.2])


def test_flux_conditional_block_propagates_invalid_position_error():
    data = _dataset(True)
    model = _build_model("explicit", flux_mode="marginalize", data=data)

    # slope = 5.0 is outside the Uniform(-1, 1) prior: -inf total density,
    # so the pushforward hook itself raises. This should propagate, not be
    # swallowed or re-labeled.
    with pytest.raises(ValueError, match="invalid position"):
        flux_conditional_block(model, [5.0, math.log(0.1)])


def test_flux_conditional_block_rejects_nonpositive_widen():
    data = _dataset(True)
    model = _build_model("explicit", flux_mode="marginalize", data=data)
    with pytest.raises(ValueError, match="widen"):
        flux_conditional_block(model, [0.2, math.log(0.1)], widen=0.0)
