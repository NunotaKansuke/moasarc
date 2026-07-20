"""P4-1: KeplerPriorBlock closed-form reference (guardrails section 8.2 set).

``KeplerPriorBlock`` is a *conditional block* (see
``moasarc.laps.structured``'s protocol docstring) over the PSK orbital DOF
``(h, k, cos_i, mean_longitude)`` that never depends on ``y`` -- it is the
literal, already-normalized prior over those coordinates (uniform on the
eccentricity-vector disk of radius ``sqrt(e_max)``, times independent
uniforms on ``cos_i`` and ``mean_longitude``), so unlike
``moasarc.laps.orbit.orbit_block``'s Method A there is no mixture fit and no
cover component: the support is exactly the prior.

Section 8.2's checklist, applied to a closed-form (non-mixture, unconditional
-- z-independent-of-y) reference:

- "mixture component weight の和" -- N/A (no mixture); replaced by an exact
  normalization check instead (the analytic integral over the full support
  is 1 by construction, since the block IS the prior; verified two ways:
  algebraically in ``test_log_prob_matches_the_closed_form_normalization``,
  and empirically via a concentric-disk mass-fraction check).
- "sample frequency と設定 weight の一致" -- the concentric-disk quantile
  test below (``P(e <= t) = t / e_max`` for a uniform disk).
- "conditional sample と conditional log_prob の同一 anchor 使用" -- N/A in
  the usual (anchor-dependent) sense since this block ignores ``y``
  entirely; replaced by an explicit y-independence check instead (same rng
  seed, different ``y``, identical output).
- "coordinate transform round-trip" -- N/A: ``(h, k, cos_i,
  mean_longitude)`` are the coordinates themselves, no transform is applied
  by this block.
- "known distribution での normalization check" -- the disk-radius CDF check
  IS this, using the closed-form uniform-disk quantile function.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from moasarc.laps.kepler_prior import KeplerPriorBlock


def test_rejects_out_of_range_e_max():
    with pytest.raises(ValueError):
        KeplerPriorBlock(e_max=0.0)
    with pytest.raises(ValueError):
        KeplerPriorBlock(e_max=1.0)
    with pytest.raises(ValueError):
        KeplerPriorBlock(e_max=-0.1)


def test_log_prob_matches_the_closed_form_normalization():
    block = KeplerPriorBlock(e_max=0.95)
    expected = -(
        math.log(math.pi) + math.log(0.95) + math.log(2.0) + math.log(2.0 * math.pi)
    )
    # An interior point (all factors well inside their supports).
    z = np.array([[0.1, -0.2, 0.3, 1.0]])
    y = np.zeros((1, 2))
    log_p = block.log_prob_conditioned(z, y)
    assert log_p.shape == (1,)
    assert log_p[0] == pytest.approx(expected)

    # Directly against the analytic disk-area / interval-length normalization:
    # integral of exp(log_p) over the full support must equal 1.
    disk_area = math.pi * 0.95
    total_mass = math.exp(expected) * disk_area * 2.0 * (2.0 * math.pi)
    assert total_mass == pytest.approx(1.0, rel=1e-12)


def test_sample_conditioned_matches_uniform_disk_quantile_function():
    # For h,k uniform on a disk of radius R=sqrt(e_max), e=h^2+k^2 has the
    # closed-form CDF P(e <= t) = t / e_max for t in [0, e_max] (area
    # proportional to r^2). Check several concentric thresholds against the
    # empirical sample frequency (guardrails 8.2 "sample frequency と設定
    # weight の一致", specialized to a known distribution).
    e_max = 0.95
    block = KeplerPriorBlock(e_max=e_max)
    n = 200_000
    y = np.zeros((n, 3))
    z = block.sample_conditioned(y, rng=np.random.default_rng(0))
    assert z.shape == (n, 4)

    h, k, cos_i, lam = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
    e = h * h + k * k

    for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
        threshold = frac * e_max
        empirical = float(np.mean(e <= threshold))
        assert empirical == pytest.approx(frac, abs=5.0e-3)

    # Independent factors: cos_i ~ U(-1,1), mean_longitude ~ U(-pi,pi).
    assert np.mean(cos_i) == pytest.approx(0.0, abs=1.0e-2)
    assert np.var(cos_i) == pytest.approx(1.0 / 3.0, rel=2.0e-2)
    assert np.mean(lam) == pytest.approx(0.0, abs=2.0e-2)
    assert np.var(lam) == pytest.approx((2.0 * math.pi) ** 2 / 12.0, rel=2.0e-2)

    # Support bounds hold for every draw.
    assert np.all(e <= e_max)
    assert np.all((cos_i >= -1.0) & (cos_i <= 1.0))
    assert np.all((lam >= -math.pi) & (lam <= math.pi))


def test_sample_and_log_prob_are_the_same_constant_density_on_support():
    # Every point KeplerPriorBlock actually draws must sit at the single
    # constant log-density value (the density is flat over its support by
    # construction) -- the closed-form analogue of guardrails 8.2's "sample
    # and log_prob describe the same distribution".
    block = KeplerPriorBlock(e_max=0.95)
    n = 4096
    y = np.zeros((n, 5))
    z = block.sample_conditioned(y, rng=np.random.default_rng(1))
    log_p = block.log_prob_conditioned(z, y)
    assert np.all(np.isfinite(log_p))
    assert np.allclose(log_p, log_p[0])
    assert log_p[0] == pytest.approx(block._log_norm)


def test_ignores_y_entirely():
    # A conditional block that doesn't actually depend on y must produce
    # bit-identical draws given the same rng regardless of y's content or
    # width -- the y-independence analogue of guardrails 8.2's anchor-
    # consistency requirement.
    block = KeplerPriorBlock(e_max=0.95)
    n = 32
    y_a = np.zeros((n, 2))
    y_b = np.full((n, 7), 123.456)
    z_a = block.sample_conditioned(y_a, rng=np.random.default_rng(42))
    z_b = block.sample_conditioned(y_b, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(z_a, z_b)

    log_p_a = block.log_prob_conditioned(z_a, y_a)
    log_p_b = block.log_prob_conditioned(z_a, y_b)
    np.testing.assert_array_equal(log_p_a, log_p_b)


def test_log_prob_conditioned_rejects_outside_support():
    block = KeplerPriorBlock(e_max=0.95)
    y = np.zeros((5, 1))
    z = np.array([
        [0.0, 0.0, 0.0, 0.0],       # interior: valid
        [1.0, 1.0, 0.0, 0.0],       # e = 2 > e_max: invalid
        [0.0, 0.0, 1.5, 0.0],       # cos_i out of [-1, 1]: invalid
        [0.0, 0.0, 0.0, 4.0],       # mean_longitude out of [-pi, pi]: invalid
        [0.1, 0.1, 0.5, 1.0],       # interior: valid
    ])
    log_p = block.log_prob_conditioned(z, y)
    assert np.isfinite(log_p[0])
    assert log_p[1] == -np.inf
    assert log_p[2] == -np.inf
    assert log_p[3] == -np.inf
    assert np.isfinite(log_p[4])


def test_row_count_and_shape_mismatches_raise():
    block = KeplerPriorBlock(e_max=0.95)
    y = np.zeros((3, 2))
    with pytest.raises(ValueError):
        block.log_prob_conditioned(np.zeros((2, 4)), y)  # row mismatch
    with pytest.raises(ValueError):
        block.log_prob_conditioned(np.zeros((3, 3)), y)  # wrong z width


def test_plugs_into_structured_reference_as_the_z_block():
    # Wiring smoke test: KeplerPriorBlock satisfies the conditional-block
    # protocol well enough to sit inside a StructuredReference next to an
    # ordinary y-block reference, and log_prob_blocks sums to log_prob.
    from moasarc.laps.structured import BlockLayout, StructuredReference
    from moasarc.laps.reference import StudentTMixture

    layout = BlockLayout(y_indices=[0, 1], z_indices=[2, 3, 4, 5])
    lc_reference = StudentTMixture.from_samples(
        np.random.default_rng(7).normal(size=(512, 2)), df=5.0,
    )
    kepler = KeplerPriorBlock(e_max=0.95)
    q0 = StructuredReference(layout, lc_reference, kepler)

    u = q0.sample(1000, rng=np.random.default_rng(3))
    assert u.shape == (1000, 6)

    log_p = q0.log_prob(u)
    blocks = q0.log_prob_blocks(u)
    assert np.allclose(blocks["lc"] + blocks["conditional"], log_p)
    assert np.all(np.isfinite(log_p))
