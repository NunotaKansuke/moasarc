"""H3 fixed-anchor orbit block: support, bridge identity, conditional-prior.

Guardrails coverage (``.note/LAPS-SMC_H3plus_agent_guardrails.md``):

- 8.1 pointwise bridge identity on the Kepler parameterization;
- 4.5 / 12.5 valid-orbit and support diagnostics (acceptance, -inf fraction);
- 8.5 conditional-prior test in its tractable reference-invariance form: with
  a z-independent likelihood the orbit-DOF posterior must not depend on which
  orbit reference produced the particles (8.6), because at lambda=1 the
  reference drops out of the target entirely;
- 4.4 Method A: the fitted mixture is the reference density; no element-space
  density or Jacobian is ever added on top (nothing here touches the target).

Requires the gapmoe ``laps-orbit-proposal`` worktree on PYTHONPATH ahead of
the editable install; skips cleanly otherwise.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import moasarc

gapmoe = pytest.importorskip("gapmoe")
pytest.importorskip("pocomc")
_orbit_proposal = pytest.importorskip(
    "gapmoe.param_types._orbit_proposal",
    reason="needs gapmoe branch laps-orbit-proposal on PYTHONPATH",
)
jnp = pytest.importorskip("jax.numpy")

from gapmoe.priors.parameterized import ParameterizedGalaxyModel

from moasarc.laps import (
    BlockLayout,
    FixedAnchorConditional,
    StructuredReference,
    StudentTMixture,
    build_bridge_factor,
    orbit_block,
    run_laps_smc,
)

from _pocomc_seed import seed_everything

_CONTEXT = {"thS": 0.5, "vEarth": (28.0, -3.0)}
_Y_ANCHOR = {"t0": 8000.0, "u0": 0.1}
_FIXED_NON_ORBIT = {
    "tE": 50.0, "rho": 0.005, "q": 0.1, "s": 1.0, "alpha": 0.5,
    "piEN": 0.1, "piEE": 0.05,
}
_ORBIT_NAMES = ("g1", "g2", "g3", "lom_szs", "lom_ar")
# Generous static coordinate boxes containing the conditional-prior support
# comfortably (sampler p99 ranges are ~10x smaller); the Uniform densities
# only add constants, the orbit DOF's real density is the galactic term's.
_ORBIT_BOUNDS = {
    "g1": (-8.0, 8.0), "g2": (-8.0, 8.0), "g3": (-8.0, 8.0),
    "lom_szs": (-80.0, 80.0), "lom_ar": (0.5, 40.0),
}
_SAMPLER_FIXED = {**_Y_ANCHOR, **_FIXED_NON_ORBIT}


class _SyntheticGalacticDensity:
    """Analytic stand-in exercising the real gapmoe Kepler mapping."""

    distance = SimpleNamespace(
        distance_pc=np.asarray([2000.0, 4000.0, 6000.0, 8000.0])
    )

    def log_density(self, ml, dl, ds, mu_n, mu_e):
        return -(ml + dl + ds + 0.01 * jnp.hypot(mu_n, mu_e))


def _synthetic_galaxy():
    density = _SyntheticGalacticDensity()
    selected = SimpleNamespace(density=density, include_event_rate=False)

    def log_density(physical, *, magnitudes=None, context=None):
        del magnitudes, context
        return density.log_density(*physical)

    state = SimpleNamespace(
        density=density,
        _selected_prior=selected,
        _conditional_prior=selected,
        log_density=log_density,
    )
    return ParameterizedGalaxyModel(
        state,
        gapmoe.ParamType(lens="binary", parallax=True, orbital_motion="kepler"),
    )


def _kepler_model():
    model = moasarc.Model()
    model.param("t0", moasarc.Normal(_Y_ANCHOR["t0"], 0.1))
    model.param("u0", moasarc.Normal(_Y_ANCHOR["u0"], 0.03))
    for name, value in _FIXED_NON_ORBIT.items():
        model.fixed(name, value)
    for name in _ORBIT_NAMES:
        model.param(name, moasarc.Uniform(*_ORBIT_BOUNDS[name]))

    # Deliberately z-independent: the orbit DOF posterior must then equal the
    # target's own conditional prior (guardrails 8.5).
    @model.likelihood
    def y_likelihood(t0, u0):
        return (
            -0.5 * ((t0 - _Y_ANCHOR["t0"]) / 0.05) ** 2
            - 0.5 * ((u0 - _Y_ANCHOR["u0"]) / 0.01) ** 2
        )

    model.galactic_prior(_synthetic_galaxy(), context=_CONTEXT)
    return model


def _structured_reference(mixture):
    y_block = StudentTMixture(
        np.asarray([_Y_ANCHOR["t0"], _Y_ANCHOR["u0"]]),
        scales=(1.0, 3.0),
        base_scale=np.asarray([0.05, 0.01]),
        df=5.0,
    )
    return StructuredReference(
        BlockLayout((0, 1), (2, 3, 4, 5, 6)),
        y_block,
        FixedAnchorConditional(mixture),
    )


def _weighted_quantile(values, weights, q):
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, values[order]))


def test_orbit_block_fit_support_and_metadata():
    mixture, info = orbit_block(
        fixed=_SAMPLER_FIXED, context=_CONTEXT, n=1024, rng=1
    )
    assert mixture.dim == 5
    assert info["columns"] == _ORBIT_NAMES
    assert info["conditioned_on"] == _SAMPLER_FIXED
    assert info["variant"] == "kepler"
    assert info["acceptance"] > 0.0
    assert info["n_cover"] > 0 and info["cover_acceptance"] > 0.0

    # Reference density is finite on fresh conditional-prior draws and far
    # outside them (layer-2 backstop): support requirement q0 > 0 on target
    # support.
    fresh = _orbit_proposal.sample_orbit_completion(
        fixed=_SAMPLER_FIXED, context=_CONTEXT, n=512,
        rng=np.random.default_rng(7),
    )
    assert np.isfinite(mixture.log_prob(fresh.draws)).all()
    assert np.isfinite(
        mixture.log_prob(np.asarray([[50.0, 50.0, 50.0, 500.0, 200.0]]))
    ).all()

    # Proposal and target share one validity definition: every block draw,
    # spliced with the conditioning values, has a finite Kepler Jacobian
    # through the public gapmoe path.
    param_type = gapmoe.ParamType(
        lens="binary", parallax=True, orbital_motion="kepler"
    )
    thetas = np.column_stack(
        [
            np.concatenate(
                [
                    np.full(64, _SAMPLER_FIXED[name])
                    for name in ("t0", "tE", "u0", "rho", "q", "s", "alpha",
                                 "piEN", "piEE")
                ]
            ).reshape(9, 64).T,
            info["draws"][:64],
        ]
    )
    for theta in thetas[:16]:
        jac = float(param_type.log_abs_det_jacobian(theta, context=_CONTEXT))
        assert math.isfinite(jac)


def test_bridge_identity_and_support_fraction():
    model = _kepler_model()
    mixture, _ = orbit_block(
        fixed=_SAMPLER_FIXED, context=_CONTEXT, n=1024, rng=2
    )
    reference = _structured_reference(mixture)
    bridge = build_bridge_factor(model, reference)

    draws = reference.sample(128, rng=np.random.default_rng(11))
    log_ref = np.asarray(reference.log_prob(draws))
    log_target = np.asarray(model.log_prob_batch(draws))
    log_bridge = np.asarray(bridge(draws))

    finite = np.isfinite(log_target)
    # Support diagnostic (guardrails 4.5/12.5): the only -inf sources are the
    # coordinate boxes clipping the y/cover tails, not invalid orbits.
    assert finite.mean() > 0.75
    # Pointwise bridge identity (8.1), including cover-tail draws.
    np.testing.assert_allclose(
        log_ref[finite] + log_bridge[finite], log_target[finite],
        rtol=0.0, atol=1.0e-9,
    )
    # Rejected points map to -inf bridge, never nan.
    assert np.all(np.isneginf(log_bridge[~finite]))


def test_conditional_prior_via_reference_invariance():
    model = _kepler_model()

    mixture_a, _ = orbit_block(
        fixed=_SAMPLER_FIXED, context=_CONTEXT, n=1024, rng=3
    )
    # Deliberately different proposal: narrowed eccentricity and lens-distance
    # priors plus different mixture scales. At lambda=1 the reference must
    # drop out, so the posterior may not follow these changes.
    # The narrowing is deliberate but not hostile: the block's layer-1 cover
    # draws keep their default wide element prior regardless, so reference B
    # still covers the support -- it just distributes its bulk differently.
    # (An intentionally crippled, cover-free reference would need far larger
    # particle budgets to recover heavy tails; that stress belongs to the H4
    # benchmark harness, not this correctness test.)
    mixture_b, _ = orbit_block(
        fixed=_SAMPLER_FIXED, context=_CONTEXT, n=1024, rng=4,
        element_prior={
            "e": lambda rng, m: rng.uniform(0.0, 0.7, m),
            "dl_frac": lambda rng, m: np.exp(
                rng.uniform(np.log(0.05), np.log(0.9), m)
            ),
        },
        scales=(1.0, 3.0),
    )

    settings = dict(
        n_total=512, n_evidence=0, progress=False,
        n_effective=192, n_active=96, precondition=False,
    )
    seed_everything(5)
    result_a = run_laps_smc(
        model, _structured_reference(mixture_a), random_state=5, **settings
    )
    seed_everything(6)
    result_b = run_laps_smc(
        model, _structured_reference(mixture_b), random_state=6, **settings
    )

    for result in (result_a, result_b):
        assert np.isfinite(result["log_target"]).all()
        assert result["weights"].sum() == pytest.approx(1.0)

    def summary(result, column):
        values = result["samples"][:, column]
        weights = result["weights"]
        median = _weighted_quantile(values, weights, 0.5)
        iqr = _weighted_quantile(values, weights, 0.75) - _weighted_quantile(
            values, weights, 0.25
        )
        return median, iqr

    # y-marginals agree (8.6): tight posteriors, so compare in units of width.
    for column in (0, 1):
        med_a, iqr_a = summary(result_a, column)
        med_b, iqr_b = summary(result_b, column)
        width = max(iqr_a, iqr_b)
        assert abs(med_a - med_b) < width
        assert 0.3 < iqr_a / iqr_b < 3.0

    # Orbit-DOF posterior is reference-invariant == equals the target's own
    # conditional prior (8.5 in tractable form). Medians/IQRs, not raw
    # moments: the conditional prior is heavy-tailed in lom_szs.
    for column in range(2, 7):
        med_a, iqr_a = summary(result_a, column)
        med_b, iqr_b = summary(result_b, column)
        width = max(iqr_a, iqr_b)
        assert abs(med_a - med_b) < width, (
            f"column {column}: medians {med_a:.3f} vs {med_b:.3f} differ by "
            f"more than one IQR ({width:.3f}) between references"
        )
        assert 0.25 < iqr_a / iqr_b < 4.0
