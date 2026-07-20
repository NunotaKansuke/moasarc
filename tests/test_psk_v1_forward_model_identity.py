"""P3-3: V1 forward-model identity between the PSK and state-vector paths.

Builds the *same* physical Kepler orbit (the Roman fast fixture truth,
also the ``.note/PSK_conventions.md`` section 6 worked example) two ways:

* Model A -- the pre-existing state-vector path: ``g1, g2, g3, lom_szs,
  lom_ar`` are ordinary ``model.param()``s (mirrors
  ``test_roman_fast_optimizer_integration.py``'s ``_model()``).
* Model B -- the PSK reparam path: those same 5 names are instead produced
  by :func:`moasarc.laps.psk.add_psk_orbit_block` from the PSK coordinates
  ``(log_s, h, k, cos_i, mean_longitude)``, with a fixed
  ``OrbitalContext(total_mass, einstein_radius_physical)`` taken directly
  from the fixture's ``lens_system`` block (the H1/H2 passthrough wiring
  is exercised separately in ``test_laps_psk_h1_h2_wiring.py``; this test
  only needs a fixed context).

The two paths must produce the *same light curve*: identical
``model.residuals(theta)`` and identical ``light_curve_likelihood``
contribution in ``log_prob_components()``. Full ``log_prob`` equality is
*not* asserted -- the two paths legitimately have different priors/
parameter counts (PSK's P4 ``KeplerPriorBlock`` does not exist yet), so
only the likelihood term, which depends solely on the decoded physical
``values``, is compared.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import moasarc

gapmoe_orbit = pytest.importorskip(
    "gapmoe.orbit.projected_kepler",
    reason="requires gapmoe branch laps-orbit-proposal on PYTHONPATH",
)

from moasarc.laps.psk import add_psk_orbit_block  # noqa: E402
from test_roman_fast_optimizer_integration import (  # noqa: E402
    LIGHT_CURVE,
    _event,
    _model as _state_vector_model,
    _truth,
)

ROOT = Path(__file__).parent / "data/roman_fast_binary_gulls"

# PSK coordinates for the same fixture orbit (.note/PSK_conventions.md
# section 6; log_s = ln(s) = ln(1.22), matches
# physical_truth.json:vbm_binary_light_curve_kepler.values[0] exactly).
_PSK_TRUTH = dict(
    log_s=0.19885085874516517,
    h=-0.177639449,
    k=-0.493175402,
    cos_i=-0.00121290856386,
    mean_longitude=-2.873162712,
)


def _psk_model(event, truth, engine="lcbinint"):
    lens_system = json.loads((ROOT / "physical_truth.json").read_text(encoding="utf-8"))[
        "lens_system"
    ]
    context = gapmoe_orbit.OrbitalContext(
        total_mass=lens_system["total_mass_msun"],
        einstein_radius_physical=lens_system["physical_einstein_radius_au"],
        proper_motion_pa=None,
        reference_epoch=0.0,
    )

    model = moasarc.Model(engine, event=event, physics=moasarc.Microlensing(
        parallax=True, orbital_motion="kepler", t_ref=truth["t0"],
    ))
    model.likelihood("gaussian", flux="fit")
    add_psk_orbit_block(model, context=context)

    non_orbital_bounds = [
        ("t0", moasarc.Uniform(truth["t0"] - .3, truth["t0"] + .3)),
        ("u0", moasarc.Uniform(.018, .045)), ("tE", moasarc.Uniform(26., 35.)),
        ("alpha", moasarc.Uniform(.08, .20)), ("rho", moasarc.LogUniform(.0012, .0025)),
        ("s", moasarc.LogUniform(1.12, 1.32)), ("q", moasarc.LogUniform(.0006, .0016)),
        ("piEN", moasarc.Uniform(.02, .22)), ("piEE", moasarc.Uniform(-.18, .04)),
    ]
    for name, prior in non_orbital_bounds:
        model.param(name, prior)
    return model


def _non_orbital_truth_vector(truth):
    return [
        truth["t0"], truth["u0"], truth["tE"], truth["alpha"],
        np.log(truth["rho"]), np.log(truth["s"]), np.log(truth["q"]),
        truth["piEN"], truth["piEE"],
    ]


@pytest.mark.parametrize("engine", ["lcbinint"])
def test_psk_and_state_vector_paths_agree_on_the_same_physical_orbit(engine):
    pytest.importorskip("lcbinint")
    raw = np.loadtxt(LIGHT_CURVE, comments="#")
    _, truth = _truth()
    event = _event(raw)

    model_a = _state_vector_model(event, truth, engine=engine)
    model_b = _psk_model(event, truth, engine=engine)

    from test_roman_fast_optimizer_integration import _optimizer_truth_vector

    theta_a = _optimizer_truth_vector(truth)
    assert model_a.param_names == [
        "t0", "u0", "tE", "alpha", "rho", "s", "q", "piEN", "piEE",
        "g1", "g2", "g3", "lom_szs", "lom_ar",
    ]

    assert model_b.param_names == [
        "t0", "u0", "tE", "alpha", "rho", "s", "q", "piEN", "piEE",
        "log_s", "h", "k", "cos_i", "mean_longitude",
    ]
    theta_b = _non_orbital_truth_vector(truth) + [
        _PSK_TRUTH["log_s"], _PSK_TRUTH["h"], _PSK_TRUTH["k"],
        _PSK_TRUTH["cos_i"], _PSK_TRUTH["mean_longitude"],
    ]

    # Both paths must decode to the same (g1, g2, g3, lom_szs, lom_ar).
    values_a = model_a.physical_values(theta_a)
    values_b = model_b.physical_values(theta_b)
    for name in ("g1", "g2", "g3", "lom_szs", "lom_ar"):
        assert values_b[name] == pytest.approx(values_a[name], abs=1.0e-8)

    # Same light curve: pointwise residual identity. A handful of points
    # near the finite-source/caustic feature amplify the ~1e-8-relative
    # orbital-element offset documented as D2 in .note/PSK_conventions.md
    # (lcbinint's kBranchEps) up to a few 1e-6 in residual units; atol is
    # set just above the observed max (2.36e-6) rather than the bulk-point
    # precision (~1e-8) to accommodate that handful without masking a
    # genuine mismatch (9142/9145 points agree well under 1e-7).
    residuals_a = np.asarray(model_a.residuals(theta_a))
    residuals_b = np.asarray(model_b.residuals(theta_b))
    assert residuals_a.shape == residuals_b.shape
    np.testing.assert_allclose(residuals_b, residuals_a, rtol=0.0, atol=5.0e-6)

    # Same likelihood term contribution (not full log_prob: priors differ
    # by construction between the two parameterizations).
    components_a = model_a.log_prob_components(theta_a)
    components_b = model_b.log_prob_components(theta_b)
    assert components_a["light_curve_likelihood"] == pytest.approx(
        components_b["light_curve_likelihood"], abs=1.0e-3
    )
