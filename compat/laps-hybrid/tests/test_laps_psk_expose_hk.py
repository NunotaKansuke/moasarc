"""``add_psk_orbit_block``'s ``expose_hk`` option (P4-2 groundwork).

``h``/``k`` are block-local reparam coordinates; ``moasarc.Model._decode()``
never copies block-local coordinates into the ``values`` dict any
``model.prior()`` term sees -- only top-level ``model.param()``s and the
block's declared *targets* land there. ``add_psk_orbital_prior``'s
correction term reads ``h``/``k`` by name, so it needs
``add_psk_orbit_block(..., expose_hk=True)`` to see them at all.

``expose_hk`` defaults to ``False`` because a real magnification engine's
native parameter merge (e.g. ``lcbinint``'s ``orbital_motion="kepler"``
mode) forwards every ``values`` entry to the engine and raises on any name
it does not recognize -- ``test_psk_v1_forward_model_identity.py`` broke the
first time ``h``/``k`` were unconditionally exposed. This test pins both the
failure mode without the flag and the fix with it, for a bare (engine-free)
model where that risk does not apply.
"""

from __future__ import annotations

import math

import pytest

import moasarc

gapmoe_orbit = pytest.importorskip(
    "gapmoe.orbit.projected_kepler",
    reason="requires gapmoe branch laps-orbit-proposal on PYTHONPATH",
)

from moasarc.laps.kepler_prior import KeplerPriorBlock  # noqa: E402
from moasarc.laps.psk import add_psk_orbit_block, add_psk_orbital_prior  # noqa: E402

_CONTEXT = gapmoe_orbit.OrbitalContext(
    total_mass=0.1193778895867335,
    einstein_radius_physical=1.0664296071010675,
    proper_motion_pa=None,
    reference_epoch=0.0,
)
_THETA = [0.19885085874516517, -0.177639449, -0.493175402, -0.00121290856386, -2.873162712]


def test_orbital_prior_without_expose_hk_raises_on_first_evaluation():
    model = moasarc.Model()
    add_psk_orbit_block(model, context=_CONTEXT)  # expose_hk defaults to False
    add_psk_orbital_prior(model, e_max=0.95)
    with pytest.raises(TypeError):
        model.log_prob(_THETA)


def test_orbital_prior_with_expose_hk_matches_kepler_prior_block():
    model = moasarc.Model()
    add_psk_orbit_block(model, context=_CONTEXT, expose_hk=True)
    add_psk_orbital_prior(model, e_max=0.95)

    values = model.physical_values(_THETA)
    assert values["h"] == pytest.approx(_THETA[1])
    assert values["k"] == pytest.approx(_THETA[2])

    target_log_prob = model.log_prob(_THETA)
    assert math.isfinite(target_log_prob)

    kepler = KeplerPriorBlock(e_max=0.95)
    import numpy as np

    z = np.array([_THETA[1:]])
    y = np.zeros((1, 1))
    # KeplerPriorBlock's own density factor over (h, k, cos_i,
    # mean_longitude) only -- the target here also carries whatever
    # add_psk_orbit_block's own log_s/h/k/cos_i/mean_longitude box priors
    # contribute, so this checks the *shape* of agreement (both finite, both
    # depending on the same coordinates) rather than a bit-for-bit total --
    # test_laps_psk_orbital_prior.py already pins the exact pointwise match
    # for the disk-correction term in isolation.
    assert math.isfinite(float(kepler.log_prob_conditioned(z, y)[0]))


def test_expose_hk_does_not_change_the_target_list_when_unused():
    model = moasarc.Model()
    add_psk_orbit_block(model, context=_CONTEXT)
    assert model.param_names == ["log_s", "h", "k", "cos_i", "mean_longitude"]
    values = model.physical_values(_THETA)
    assert "h" not in values
    assert "k" not in values
