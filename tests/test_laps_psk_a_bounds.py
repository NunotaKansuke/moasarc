"""P4-2: target-side a_min/a_max cutoff, reference/target asymmetry.

``.note/PSK_conventions.md`` section 4 / ``.note/PSK-LAPS_implementation_plan.md``
section 11.1 option 1: a-bounds are enforced only on the *target* side (a
pure cutoff, zero added log-density inside the bounds -- the log-uniform-in-a
prior itself is already represented by the flat prior on ``log_s``) and never
folded into a *reference*'s normalization. This test exercises
``add_psk_orbit_block(..., expose_a=...)`` and ``add_psk_a_bounds_prior``
together and confirms the intended asymmetry: the target can be driven to
``-inf`` purely by ``a`` leaving ``[a_min, a_max]`` while
``KeplerPriorBlock`` (which never reads ``a``) stays finite at the exact
same ``(h, k, cos_i, mean_longitude)`` point.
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

from moasarc.laps.kepler_prior import KeplerPriorBlock  # noqa: E402
from moasarc.laps.psk import add_psk_a_bounds_prior, add_psk_orbit_block  # noqa: E402

# Roman fast fixture anchor (.note/PSK_conventions.md section 6), same
# numbers used throughout P3's tests.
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


def _true_a():
    state = gapmoe_orbit.ProjectedKeplerState(
        log_s=_PSK_TRUTH["log_s"], projected_pa=0.0, h=_PSK_TRUTH["h"],
        k=_PSK_TRUTH["k"], cos_i=_PSK_TRUTH["cos_i"],
        mean_longitude=_PSK_TRUTH["mean_longitude"],
    )
    result = gapmoe_orbit.forward(state, _CONTEXT)
    return float(result.a)


def _build_model(*, a_min, a_max):
    model = moasarc.Model()
    add_psk_orbit_block(model, context=_CONTEXT, expose_a="a")
    add_psk_a_bounds_prior(model, a_name="a", a_min=a_min, a_max=a_max)
    return model


def _theta():
    return [
        _PSK_TRUTH["log_s"], _PSK_TRUTH["h"], _PSK_TRUTH["k"],
        _PSK_TRUTH["cos_i"], _PSK_TRUTH["mean_longitude"],
    ]


def test_expose_a_matches_the_independent_forward_call():
    a_true = _true_a()
    model = _build_model(a_min=1.0e-3, a_max=1.0e3)
    assert model.param_names == ["log_s", "h", "k", "cos_i", "mean_longitude"]
    values = model.physical_values(_theta())
    assert values["a"] == pytest.approx(a_true, rel=1.0e-10)


def test_a_bounds_reject_outside_but_not_inside():
    a_true = _true_a()

    inside = _build_model(a_min=a_true * 0.5, a_max=a_true * 2.0)
    assert math.isfinite(inside.log_prob(_theta()))

    below = _build_model(a_min=a_true * 1.1, a_max=a_true * 5.0)
    assert below.log_prob(_theta()) == -math.inf

    above = _build_model(a_min=a_true * 0.01, a_max=a_true * 0.9)
    assert above.log_prob(_theta()) == -math.inf


def test_a_bounds_add_no_density_inside_the_cutoff():
    # Purely a step function: log_prob with a wide vs. narrow (but still
    # containing) a-window must be identical -- no extra density term is
    # smuggled in alongside the cutoff.
    a_true = _true_a()
    wide = _build_model(a_min=a_true * 1.0e-3, a_max=a_true * 1.0e3)
    narrow = _build_model(a_min=a_true * 0.999, a_max=a_true * 1.001)
    theta = _theta()
    assert wide.log_prob(theta) == pytest.approx(narrow.log_prob(theta), rel=1.0e-12)


def test_reference_stays_finite_outside_a_bounds_while_target_does_not():
    # The reference/target asymmetry option 1 requires: KeplerPriorBlock
    # (the LAPS-SMC reference for h,k,cos_i,mean_longitude) never consults
    # 'a' at all, so it must stay exactly as finite when a-bounds reject the
    # target as when they don't -- the whole point of keeping a-bounds off
    # the reference's normalization.
    a_true = _true_a()
    kepler = KeplerPriorBlock(e_max=0.95)
    z = np.array([[
        _PSK_TRUTH["h"], _PSK_TRUTH["k"], _PSK_TRUTH["cos_i"],
        _PSK_TRUTH["mean_longitude"],
    ]])
    y = np.zeros((1, 1))
    log_reference = kepler.log_prob_conditioned(z, y)[0]
    assert math.isfinite(log_reference)

    rejecting_model = _build_model(a_min=a_true * 1.1, a_max=a_true * 5.0)
    assert rejecting_model.log_prob(_theta()) == -math.inf

    # Same reference value regardless -- it was never a function of a-bounds
    # (a_min/a_max are not even parameters KeplerPriorBlock accepts).
    log_reference_again = kepler.log_prob_conditioned(z, y)[0]
    assert log_reference_again == log_reference


def test_a_bounds_reject_invalid_ordering():
    model = moasarc.Model()
    add_psk_orbit_block(model, context=_CONTEXT, expose_a="a")
    with pytest.raises(ValueError):
        add_psk_a_bounds_prior(model, a_name="a", a_min=5.0, a_max=1.0)
    with pytest.raises(ValueError):
        add_psk_a_bounds_prior(model, a_name="a", a_min=-1.0, a_max=1.0)


def test_expose_a_name_collision_raises():
    model = moasarc.Model()
    with pytest.raises(ValueError):
        add_psk_orbit_block(model, context=_CONTEXT, expose_a="g1")
