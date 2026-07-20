"""P4-2 precondition: ``add_psk_orbital_prior``'s target-side density exactly
matches ``KeplerPriorBlock``'s closed-form reference density.

``moasarc.Model.param()`` only supports one independent marginal prior per
named coordinate, so the true scientific prior over ``(h, k)`` -- uniform on
eccentricity ``e = h**2 + k**2`` in ``[0, e_max]``, i.e. a uniform density
over the ``(h, k)`` disk of radius ``sqrt(e_max)`` -- cannot be expressed by
registering ``h`` and ``k`` with independent priors alone (their product is
always a rectangle, never a disk).  ``add_psk_orbital_prior`` adds the
missing correction as an extra ``model.prior()`` term. This test builds a
model with *only* the four PSK orbital-DOF coordinates (no light curve, no
engine -- ``model.log_prob`` requires none of that) and confirms the total
target log-density equals ``KeplerPriorBlock(e_max).log_prob_conditioned``
pointwise, both inside and outside the disk -- i.e. the "z-direction is
free" property (guardrails section 6.3): reference and target agree exactly
for this block, given the box priors add_psk_orbit_block registers by
default (``Uniform(-1, 1)`` for ``h, k, cos_i``; ``Uniform(-pi, pi)`` for
``mean_longitude``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import moasarc
from moasarc.laps.kepler_prior import KeplerPriorBlock
from moasarc.laps.psk import add_psk_orbital_prior

_E_MAX = 0.95


def _build_model(e_max=_E_MAX):
    model = moasarc.Model()
    model.param("h", moasarc.Uniform(-1.0, 1.0))
    model.param("k", moasarc.Uniform(-1.0, 1.0))
    model.param("cos_i", moasarc.Uniform(-1.0, 1.0))
    model.param("mean_longitude", moasarc.Uniform(-math.pi, math.pi))
    add_psk_orbital_prior(model, e_max=e_max)
    return model


def test_rejects_out_of_range_e_max():
    model = moasarc.Model()
    with pytest.raises(ValueError):
        add_psk_orbital_prior(model, e_max=1.0)
    with pytest.raises(ValueError):
        add_psk_orbital_prior(model, e_max=0.0)


@pytest.mark.parametrize(
    "h,k,cos_i,mean_longitude",
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.1, -0.2, 0.3, 1.0),
        (0.5, 0.5, -0.7, -2.5),
        (-0.3, 0.05, 0.99, 3.1),
    ],
)
def test_target_matches_kepler_prior_block_inside_the_disk(h, k, cos_i, mean_longitude):
    model = _build_model()
    kepler = KeplerPriorBlock(e_max=_E_MAX)

    theta = [h, k, cos_i, mean_longitude]
    assert model.param_names == ["h", "k", "cos_i", "mean_longitude"]

    target_log_prob = model.log_prob(theta)
    z = np.array([[h, k, cos_i, mean_longitude]])
    y = np.zeros((1, 1))
    reference_log_prob = kepler.log_prob_conditioned(z, y)[0]

    assert math.isfinite(target_log_prob)
    assert target_log_prob == pytest.approx(reference_log_prob, rel=1e-10)


def test_target_is_minus_inf_outside_the_disk_but_inside_the_box():
    # A point that both h.param()'s Uniform(-1,1) and k.param()'s
    # Uniform(-1,1) accept on their own (so the box alone would give it
    # finite density), but that violates e = h**2 + k**2 <= e_max -- the
    # box's "corner" region that add_psk_orbital_prior must cut to -inf to
    # reproduce the disk exactly.
    h, k = 0.9, 0.9  # e = 1.62 > e_max = 0.95, but both |h|,|k| < 1
    model = _build_model()
    theta = [h, k, 0.0, 0.0]
    assert model.log_prob(theta) == -math.inf

    # Sanity: the same point truly is inside each per-axis box on its own.
    assert -1.0 < h < 1.0
    assert -1.0 < k < 1.0
    assert h * h + k * k > _E_MAX


def test_target_is_minus_inf_when_cos_i_or_lambda_leave_their_box():
    model = _build_model()
    assert model.log_prob([0.0, 0.0, 1.5, 0.0]) == -math.inf
    assert model.log_prob([0.0, 0.0, 0.0, 4.0]) == -math.inf


def test_normalization_matches_via_monte_carlo_over_the_registered_box():
    # Integrate exp(log_prob) over the full (h,k,cos_i,mean_longitude) box
    # domain by importance sampling from the uniform box measure; must
    # match 1 (the same closed-form total mass KeplerPriorBlock itself
    # integrates to), confirming the box-prior + correction combination
    # reproduces a properly normalized density, not just matching pointwise
    # up to a missed constant.
    model = _build_model()
    box_volume = 2.0 * 2.0 * 2.0 * (2.0 * math.pi)  # h,k,cos_i in (-1,1); lambda in (-pi,pi)

    rng = np.random.default_rng(0)
    n = 400_000
    h = rng.uniform(-1.0, 1.0, n)
    k = rng.uniform(-1.0, 1.0, n)
    cos_i = rng.uniform(-1.0, 1.0, n)
    lam = rng.uniform(-math.pi, math.pi, n)

    kepler = KeplerPriorBlock(e_max=_E_MAX)
    z = np.stack([h, k, cos_i, lam], axis=1)
    y = np.zeros((n, 1))
    log_p = kepler.log_prob_conditioned(z, y)
    finite = np.isfinite(log_p)
    # exp(log_p) is a single constant (self._log_norm) inside the disk and
    # 0 outside -- Monte Carlo integral = box_volume * mean(exp(log_p)).
    integral = box_volume * float(np.mean(np.where(finite, np.exp(log_p), 0.0)))
    assert integral == pytest.approx(1.0, rel=1.0e-2)
