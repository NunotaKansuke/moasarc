"""P4-2: the full three-factor PSK reference q0 = q_LC(y) * q_Gal(g|y) *
q_Kep(h,k,c_i,lambda) (``.note/PSK-LAPS_implementation_plan.md`` section
6.1), assembled from existing building blocks:

- q_LC(y): a :class:`~moasarc.laps.reference.StudentTMixture` fit anchored at
  the truth, over ``y = (slope, log_s)`` -- the light-curve/orbital-scale
  coordinates plan 6.1 says belong to ``q_LC`` ("log s と alpha は q_LC に
  含める").
- q_Gal(g|y): ``g = log_thetaS`` (H2's explicit ``theta_star`` coordinate,
  plan 6.1's "explicit D_S, theta_star など"), wrapped as the degenerate
  fixed-anchor conditional (H3 Step 1 MVP) via
  ``FixedAnchorConditional(flux_conditional_block(model, theta_anchor))`` --
  ``reference.py``'s documented purpose for that helper.
- q_Kep(h,k,c_i,lambda): the P4-1 closed-form :class:`KeplerPriorBlock`.

``q_Gal`` and ``q_Kep`` are nested into a single ``conditional`` via the new
``ProductConditional`` (P4-2 groundwork) and plugged into an outer
``StructuredReference`` alongside ``q_LC`` -- exactly the nesting
``ProductConditional``'s docstring describes.

This test verifies the guardrails-section-8.1 content that actually matters
for a pointwise bridge identity (the bridge itself, ``target - reference``,
is trivial by construction in ``build_bridge_factor``): that q0's support
covers the target's, and that the a-bounds asymmetry from
``.note/PSK-LAPS_implementation_plan.md`` section 11.1 option 1 holds in this
concrete composed reference -- ``KeplerPriorBlock`` (and therefore all of
q0) stays finite regardless of where ``a`` lands, while only the *target*
(via ``add_psk_a_bounds_prior``) rejects points with ``a`` outside
``[a_min, a_max]`` -- together with an invalid-fraction diagnostic showing
that rejection rate rising sharply once the a-window excludes the truth.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import moasarc

gapmoe_orbit = pytest.importorskip(
    "gapmoe.orbit.projected_kepler",
    reason="requires gapmoe branch laps-orbit-proposal on PYTHONPATH",
)
jax = pytest.importorskip("jax")
jnp = jax.numpy

from moasarc.laps.kepler_prior import KeplerPriorBlock  # noqa: E402
from moasarc.laps.pocomc_adapter import build_bridge_factor  # noqa: E402
from moasarc.laps.psk import (  # noqa: E402
    add_psk_a_bounds_prior,
    add_psk_orbit_block,
    add_psk_orbital_prior,
)
from moasarc.laps.reference import StudentTMixture, flux_conditional_block  # noqa: E402
from moasarc.laps.structured import (  # noqa: E402
    BlockLayout,
    FixedAnchorConditional,
    ProductConditional,
    StructuredReference,
)

_PSK_TRUTH = dict(
    log_s=0.19885085874516517,
    h=-0.177639449,
    k=-0.493175402,
    cos_i=-0.00121290856386,
    mean_longitude=-2.873162712,
)
_CONTEXT = gapmoe_orbit.OrbitalContext(
    total_mass=0.1193778895867335,
    einstein_radius_physical=1.0664296071010675,
    proper_motion_pa=None,
    reference_epoch=0.0,
)
_SLOPE_TRUTH = 0.2
_LOG_THETA_S_TRUTH = math.log(1.0e-3)
_E_MAX = 0.95


def _linear_curve(times, values):
    return 1.0 + values["slope"] * np.asarray(times, dtype=float)


class _DummyGalaxy:
    names = ("g1",)

    def log_density(self, theta, *, context):
        del theta
        thS = context["thS"]
        return -0.5 * (jnp.log(thS) - math.log(1.0e-3)) ** 2


def _true_a():
    state = gapmoe_orbit.ProjectedKeplerState(
        log_s=_PSK_TRUTH["log_s"], projected_pa=0.0, h=_PSK_TRUTH["h"],
        k=_PSK_TRUTH["k"], cos_i=_PSK_TRUTH["cos_i"],
        mean_longitude=_PSK_TRUTH["mean_longitude"],
    )
    return float(gapmoe_orbit.forward(state, _CONTEXT).a)


def _build_model(*, a_min, a_max):
    time = np.linspace(-1.0, 1.0, 8)
    flux = 100.0 * _linear_curve(time, {"slope": _SLOPE_TRUTH}) + 5.0
    data = moasarc.Dataset(time, flux, np.full_like(time, 2.0), "d")

    model = moasarc.Model(light_curve=_linear_curve, data=data)
    add_psk_orbit_block(model, context=_CONTEXT, expose_a="a", expose_hk=True)
    add_psk_orbital_prior(model, e_max=_E_MAX)
    add_psk_a_bounds_prior(model, a_name="a", a_min=a_min, a_max=a_max)

    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.param("log_thetaS", moasarc.Flat(math.log(1.0e-5), math.log(1.0e-1)))
    model.likelihood("gaussian", flux="fit")

    @model.theta_star(mode="explicit", param="log_thetaS")
    def relation(fluxes):
        return jnp.log(fluxes["d"]["Fs"] * 1.0e-3), jnp.asarray(0.1)

    model.galactic_prior(_DummyGalaxy(), context={})

    assert model.param_names == [
        "slope", "log_thetaS", "log_s", "h", "k", "cos_i", "mean_longitude",
    ]
    return model


def _truth_theta():
    return [
        _SLOPE_TRUTH, _LOG_THETA_S_TRUTH, _PSK_TRUTH["log_s"], _PSK_TRUTH["h"],
        _PSK_TRUTH["k"], _PSK_TRUTH["cos_i"], _PSK_TRUTH["mean_longitude"],
    ]


def _build_q0(model):
    theta_anchor = _truth_theta()
    lc_reference = StudentTMixture.from_samples(
        np.stack(
            [
                np.random.default_rng(0).normal(_SLOPE_TRUTH, 0.05, 4096),
                np.random.default_rng(1).normal(_PSK_TRUTH["log_s"], 0.05, 4096),
            ],
            axis=1,
        ),
        df=5.0,
    )
    gal_reference = FixedAnchorConditional(flux_conditional_block(model, theta_anchor))
    kep_reference = KeplerPriorBlock(e_max=_E_MAX)

    # param_names = [slope(0,y), log_thetaS(1,g), log_s(2,y), h(3,kep),
    # k(4,kep), cos_i(5,kep), mean_longitude(6,kep)].
    layout = BlockLayout(y_indices=[0, 2], z_indices=[1, 3, 4, 5, 6])
    # Local to the z-block: log_thetaS is z-position 0, the kepler
    # coordinates are z-positions 1..4.
    inner = ProductConditional(
        [([0], gal_reference), ([1, 2, 3, 4], kep_reference)], names=["gal", "kep"]
    )
    return StructuredReference(layout, lc_reference, inner)


def test_q0_is_finite_and_normalized_looking_at_the_truth():
    a_true = _true_a()
    model = _build_model(a_min=a_true * 0.5, a_max=a_true * 2.0)
    q0 = _build_q0(model)
    theta = _truth_theta()
    assert math.isfinite(float(q0.log_prob(theta)[0]))
    assert math.isfinite(model.log_prob(theta))


def test_bridge_factor_is_pointwise_target_minus_reference():
    a_true = _true_a()
    model = _build_model(a_min=a_true * 0.5, a_max=a_true * 2.0)
    q0 = _build_q0(model)
    bridge = build_bridge_factor(model, q0)

    rng = np.random.default_rng(5)
    u = q0.sample(256, rng=rng)
    log_target = np.asarray(model.log_prob_batch(u), dtype=float)
    log_reference = q0.log_prob(u)
    log_bridge = bridge(u)

    accepted = log_target > -np.inf
    assert np.any(accepted)
    np.testing.assert_allclose(
        log_bridge[accepted], (log_target - log_reference)[accepted], rtol=1e-10,
    )
    assert np.all(log_bridge[~accepted] == -np.inf)

    # Single-point path (pocoMC's vectorize=False branch) agrees too.
    theta = _truth_theta()
    assert bridge(np.asarray(theta)) == pytest.approx(
        model.log_prob(theta) - q0.log_prob(theta), rel=1e-10,
    )


def test_a_bounds_asymmetry_reference_finite_target_minus_inf():
    # q0 is built once from a wide-a-bounds model (so the truth anchor used
    # to fit q_Gal's fixed-anchor Student-t is a valid, finite-density point
    # to fit at) and then evaluated against a *different* target model whose
    # a-bounds exclude the truth -- exactly the asymmetry option 1 requires:
    # the reference is built and evaluated with no reference to a-bounds at
    # all, while only the target enforces them.
    a_true = _true_a()
    reference_model = _build_model(a_min=a_true * 1.0e-3, a_max=a_true * 1.0e3)
    q0 = _build_q0(reference_model)

    rejecting_model = _build_model(a_min=a_true * 1.1, a_max=a_true * 5.0)
    theta = _truth_theta()

    assert rejecting_model.log_prob(theta) == -math.inf
    assert math.isfinite(float(q0.log_prob(theta)[0]))

    # Confirm it is specifically the kep sub-block (KeplerPriorBlock, which
    # has no notion of 'a') carrying that finite value, not some accident of
    # the other blocks.
    y, z = q0.layout.split(np.asarray(theta).reshape(1, -1))
    blocks = q0.conditional.log_prob_blocks(z, y)
    assert math.isfinite(float(blocks["kep"][0]))


def test_invalid_fraction_spikes_when_a_bounds_exclude_the_truth_region():
    # One reference (fit from a wide-a-bounds model, per the note above)
    # reused against two target models with different a-bounds -- the
    # invalid-fraction diagnostic (P4-2) is a property of how much of q0's
    # support the *target*'s a-bounds reject, not of q0 itself.
    a_true = _true_a()
    rng = np.random.default_rng(11)
    reference_model = _build_model(a_min=a_true * 1.0e-3, a_max=a_true * 1.0e3)
    q0 = _build_q0(reference_model)

    wide_model = _build_model(a_min=a_true * 0.2, a_max=a_true * 5.0)
    u_wide = q0.sample(4000, rng=rng)
    lp_wide = np.asarray(wide_model.log_prob_batch(u_wide), dtype=float)
    invalid_wide = float(np.mean(lp_wide == -np.inf))

    narrow_model = _build_model(a_min=a_true * 1.5, a_max=a_true * 2.0)
    u_narrow = q0.sample(4000, rng=rng)
    lp_narrow = np.asarray(narrow_model.log_prob_batch(u_narrow), dtype=float)
    invalid_narrow = float(np.mean(lp_narrow == -np.inf))

    assert invalid_narrow > invalid_wide
    assert invalid_narrow > 0.9
