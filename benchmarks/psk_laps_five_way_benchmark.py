"""P5-1/P5-2: five-way LAPS-SMC comparison on the Roman fast fixture.

``.note/PSK-LAPS_implementation_plan.md`` section P5 calls for 5 comparison
methods -- A standard pocoMC (scientific prior directly), B legacy LAPS
global Student-t, C H3 fixed-anchor (frozen baseline), D standard Kepler
elements direct, E PSK-LAPS -- run on a common event with a common metrics
set (ESS/N_like, ESS/wall, first_lambda, invalid_fraction, evidence
variance, reference-construction cost).

Two coordinate systems, both against the same real Roman fixture event:

- PSK coordinates (A, E): reuse ``tests/test_laps_psk_production_run.py``'s
  exact, already-validated production model/reference construction (P4-3).
- state-vector Kepler elements -- ``g1, g2, g3, lom_szs, lom_ar`` sampled
  directly, no PSK reparam (B, C, D): reuse
  ``tests/test_roman_fast_optimizer_integration.py``'s ``_model()``, the
  same "old state-vector path" ``tests/test_psk_v1_forward_model_identity.py``
  already cross-validates against the PSK path (V1 forward-model identity).

Per method:

- A: :class:`~moasarc.laps.reference.IndependentPriorReference` over all 14
  PSK-model coordinates -- i.e. the model's own registered per-coordinate
  priors, replayed with *no* LAPS fitting/anchoring at all (the textbook
  "hand pocoMC the raw prior" baseline).
- B: a single *global*, non-block :class:`~moasarc.laps.reference.StudentTMixture`
  over all 14 state-vector coordinates, jittered around the truth anchor --
  the pre-H3 LAPS baseline (no block structure at all, unlike C/E).
- C: H3's ``orbit_block`` (gapmoe's conditional orbit-completion sampler,
  fixed-anchored at the truth's 9 non-orbit values) as the orbital-DOF
  block, nested with a fixed-anchor Student-t reference over the 9
  light-curve/scale coordinates via :class:`~moasarc.laps.structured.StructuredReference`
  -- H3's already-tested pipeline (``tests/test_laps_orbit_block.py``),
  wired here against the *real* fixture for the first time (needs a real
  ``vEarth``, computed via ``gapmoe.EarthMotion.calc_vEarth`` from the
  fixture's own sky coordinates and reference epoch, rather than the
  existing test's synthetic placeholder).
- D: :class:`~moasarc.laps.reference.IndependentPriorReference` over all 14
  state-vector coordinates -- the state-vector analogue of A.
- E: the P4-2/P4-3 ``StructuredReference`` (fixed-anchor Student-t over the
  10 light-curve/scale coordinates x :class:`~moasarc.laps.kepler_prior.KeplerPriorBlock`
  over the 4 orbital DOF).

Metrics are collected generically (``smc_run_diagnostics`` for
``first_lambda``/``rejuvenation_acceptance``, ``bridge_block_diagnostics``
for per-block ESS/Pareto-k when the reference supports block decomposition)
rather than via ``run_diagnostics``/``projected_kepler_diagnostics``, which
are PSK-coordinate-specific (they re-derive ``gapmoe.orbit.projected_kepler.forward``
from ``(log_s, h, k, cos_i, mean_longitude)`` columns that simply do not
exist in the state-vector models B/C/D use) -- a real structural mismatch
found while extending this script from A/E-only to all 5 methods.

Run directly (not via pytest): needs a real ``lcbinint``, ``pocomc``, and
``gapmoe`` (branch ``laps-orbit-proposal``) on ``PYTHONPATH``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import moasarc  # noqa: E402
from moasarc.laps.diagnostics import bridge_block_diagnostics, smc_run_diagnostics  # noqa: E402
from moasarc.laps.ess import importance_ess  # noqa: E402
from moasarc.laps.kepler_prior import KeplerPriorBlock  # noqa: E402
from moasarc.laps.orbit import orbit_block  # noqa: E402
from moasarc.laps.pocomc_adapter import run_laps_smc  # noqa: E402
from moasarc.laps.reference import IndependentPriorReference, StudentTMixture  # noqa: E402
from moasarc.laps.structured import (  # noqa: E402
    BlockLayout,
    FixedAnchorConditional,
    StructuredReference,
)
from _pocomc_seed import seed_everything  # noqa: E402
from test_laps_psk_production_run import (  # noqa: E402
    _production_model,
    _production_q0,
    _roman_context,
    _roman_fixture,
)
from test_roman_fast_optimizer_integration import (  # noqa: E402
    _model as _state_vector_model,
    _optimizer_truth_vector,
)

_E_MAX = 0.95
_THS_MAS = 0.000252352244  # .note/PSK_conventions.md section 6 worked example
_SKY_RA_DEG, _SKY_DEC_DEG = 267.3428728814, -29.9132437429

_NON_ORBITAL_PRIORS = {
    "u0": moasarc.Uniform(0.018, 0.045),
    "tE": moasarc.Uniform(26.0, 35.0),
    "alpha": moasarc.Uniform(0.08, 0.20),
    "rho": moasarc.LogUniform(0.0012, 0.0025),
    "s": moasarc.LogUniform(1.12, 1.32),
    "q": moasarc.LogUniform(0.0006, 0.0016),
    "piEN": moasarc.Uniform(0.02, 0.22),
    "piEE": moasarc.Uniform(-0.18, 0.04),
}

_STATE_VECTOR_ORBITAL_PRIORS = {
    "g1": moasarc.Uniform(-0.0015, 0.0015),
    "g2": moasarc.Uniform(-0.0015, 0.0015),
    "g3": moasarc.Uniform(-0.0060, -0.0020),
    "lom_szs": moasarc.Uniform(0.10, 0.45),
    "lom_ar": moasarc.Uniform(0.90, 1.30),
}

# Same scale test_laps_psk_production_run.py calibrated to a completing,
# seed-stable run (~4-5 min total for 2 seeds with the real engine); reused
# here unchanged so results are comparable to that file's own numbers.
_RUN_SETTINGS = dict(
    n_total=64, n_evidence=0, progress=False,
    n_effective=32, n_active=16, n_steps=1, n_max_steps=2,
    precondition=False,
)


def _method_a_reference(truth):
    priors = {"t0": moasarc.Uniform(truth["t0"] - 0.3, truth["t0"] + 0.3)}
    priors.update(_NON_ORBITAL_PRIORS)
    priors.update({
        "log_s": moasarc.Uniform(-3.0, 3.0),
        "cos_i": moasarc.Uniform(-1.0, 1.0),
        "mean_longitude": moasarc.Uniform(-math.pi, math.pi),
    })
    non_hk = IndependentPriorReference(priors)
    # h, k get the true joint scientific prior on this production model:
    # add_psk_orbit_block's own default Uniform(-1,1)^2 box (this production
    # configuration does not register add_psk_orbital_prior's disk
    # correction -- expose_hk is incompatible with the real lcbinint engine,
    # see test_laps_psk_production_run.py's module docstring -- so the
    # box, not KeplerPriorBlock's disk, is this model's actual (h, k) prior).
    hk = FixedAnchorConditional(
        IndependentPriorReference(
            {"h": moasarc.Uniform(-1.0, 1.0), "k": moasarc.Uniform(-1.0, 1.0)}
        )
    )
    layout = BlockLayout(
        y_indices=list(range(9)) + [9, 12, 13], z_indices=[10, 11],
    )
    return StructuredReference(layout, non_hk, hk)


def _method_e_reference(truth):
    return _production_q0(truth)


def _state_vector_truth_row(truth):
    return _optimizer_truth_vector(truth)


def _state_vector_lc_reference(truth):
    # Same jitter-around-truth convention as _production_q0's lc_reference
    # (P4-3), extended to this model's 9 non-orbital coordinates (t0 in
    # physical space, rho/s/q already log-transformed to match the model's
    # own optimizer-space coordinates).
    anchor = np.asarray(_state_vector_truth_row(truth)[:9], dtype=float)
    jitter = np.array([0.02, 0.002, 0.3, 0.005, 0.02, 0.01, 0.02, 0.01, 0.01])
    y_samples = anchor[None, :] + jitter * np.random.default_rng(10).normal(
        size=(4096, 9)
    )
    return StudentTMixture.from_samples(y_samples, df=5.0)


def _method_b_reference(truth):
    # Legacy LAPS: a single *global*, non-block Student-t over all 14
    # state-vector coordinates -- no per-block structure at all (unlike C's
    # StructuredReference split), the pre-H3 baseline.
    anchor = np.asarray(_state_vector_truth_row(truth), dtype=float)
    jitter = np.array([
        0.02, 0.002, 0.3, 0.005, 0.02, 0.01, 0.02, 0.01, 0.01,
        3.0e-4, 3.0e-4, 8.0e-4, 0.07, 0.08,
    ])
    samples = anchor[None, :] + jitter * np.random.default_rng(11).normal(
        size=(4096, 14)
    )
    return StudentTMixture.from_samples(samples, df=5.0)


# orbit_block's *default* element_prior (gapmoe's own wide astrophysical
# e/cos_i/omega/mean_anomaly/dl_frac prior) has essentially zero overlap
# with this production model's g1-g5 box priors, which were optimizer-fit
# to a very narrow range specific to this event: measured directly, 0/512
# draws landed in the joint box (per-coordinate acceptance implied a joint
# rate of roughly 1e-6). This is a genuine A_SUPPORT_MISMATCH-class finding
# (design doc section 9.1), not a code bug -- fixed here by overriding
# element_prior with a narrow jitter around the *exact* Kepler elements this
# event's known (h, k, cos_i, mean_longitude) PSK truth implies
# (e = h^2+k^2, omega = atan2(k, h), mean_anomaly = wrap(mean_longitude -
# omega), cos_i shared verbatim with the PSK convention -- PSK_conventions.md
# never touches inclination) plus dl_frac = DL / DL_max derived from the
# fixture's own lens_system distance/parallax fields. Verified these five
# numbers reproduce the fixture's known g1-g5 truth to 7 significant figures
# via a delta-function element_prior before choosing this jitter scale
# (0.01 gives 99.85% joint in-box acceptance on 2000 candidate draws,
# checked directly against gapmoe's own _candidates_kepler forward
# simulation -- still real spread, not a delta function, but no longer a
# ~1e-6-acceptance mismatch).
_TRUTH_ELEMENTS = dict(
    e=0.2747777509788852, omega=-1.9165247665638578,
    mean_anomaly=-0.9566379454361424, cos_i=-0.00121290856386,
    dl_frac=0.1538026650757815,
)
_ELEMENT_JITTER_SCALE = 0.01
# The layer-1 cover draws (guardrails 3.4): 5x the main jitter scale, still
# centered at the same truth-derived elements. gapmoe's own default cover
# (a generic, very wide astrophysical prior) blows the fitted mixture's
# scale out to +-2 against a +-0.0015 box (measured directly, see the
# comment at the orbit_block() call below) -- but *disabling* the cover
# layer entirely (the first fix) sacrifices H3's designed-in generic tail-
# coverage guarantee and leaves the reference anchored with zero safety
# margin, which is unrealistic for how H3 is meant to be used. This
# moderate width is a middle ground: real extra spread beyond the tight
# main jitter (measured 56.8% joint in-box acceptance for the cover draws
# alone at n=2000, vs. the main prior's 99.85%), without the catastrophic
# blowup of gapmoe's fully-generic default.
_COVER_JITTER_SCALE = 0.05


def _method_c_reference(truth, *, n=1024):
    from gapmoe.EarthMotion import calc_vEarth

    fixed = {
        "t0": truth["t0"], "u0": truth["u0"], "tE": truth["tE"],
        "rho": truth["rho"], "q": truth["q"], "s": truth["s"],
        "alpha": truth["alpha"], "piEN": truth["piEN"], "piEE": truth["piEE"],
    }
    v_north, v_east = calc_vEarth(truth["t0"], _SKY_RA_DEG, _SKY_DEC_DEG)
    context = {"thS": _THS_MAS, "vEarth": (v_north, v_east)}

    def _element_prior_at(scale):
        return {
            "e": lambda rng, m: np.clip(
                _TRUTH_ELEMENTS["e"] + scale * rng.normal(size=m), 0.0, 0.95,
            ),
            "cos_i": lambda rng, m: np.clip(
                _TRUTH_ELEMENTS["cos_i"] + scale * rng.normal(size=m), -1.0, 1.0,
            ),
            "omega": lambda rng, m: _TRUTH_ELEMENTS["omega"] + scale * rng.normal(size=m),
            "mean_anomaly": lambda rng, m: (
                _TRUTH_ELEMENTS["mean_anomaly"] + scale * rng.normal(size=m)
            ),
            "dl_frac": lambda rng, m: np.clip(
                _TRUTH_ELEMENTS["dl_frac"] + scale * rng.normal(size=m), 1.0e-4, 10.0,
            ),
        }

    # orbit_block's cover_fraction=0.1 default always draws an additional
    # 10% using its own *default* (wide, generic astrophysical)
    # cover_element_prior, mixed into the same StudentTMixture fit --
    # measured directly: with the true gapmoe default, the fitted mixture's
    # g1 samples ranged over [-2.0, 1.36] against a +-0.0015 box, since the
    # wide cover draws dominate the fit's empirical scale. Disabling the
    # cover layer entirely would fix the crash but sacrifices H3's
    # designed-in generic tail-coverage guarantee, leaving the reference
    # anchored with zero safety margin -- unrealistic for how H3 is meant to
    # be used. Passing a *moderate*-width cover_element_prior instead (5x
    # the main jitter, still centered at the same truth-derived elements --
    # see _COVER_JITTER_SCALE) keeps the cover layer meaningfully active
    # while avoiding that blowup.
    mixture, _info = orbit_block(
        fixed=fixed, context=context, n=n,
        element_prior=_element_prior_at(_ELEMENT_JITTER_SCALE),
        cover_element_prior=_element_prior_at(_COVER_JITTER_SCALE),
        rng=21,
    )

    lc_reference = _state_vector_lc_reference(truth)
    layout = BlockLayout(y_indices=list(range(9)), z_indices=[9, 10, 11, 12, 13])
    return StructuredReference(layout, lc_reference, FixedAnchorConditional(mixture))


def _method_d_reference(truth):
    priors = {"t0": moasarc.Uniform(truth["t0"] - 0.3, truth["t0"] + 0.3)}
    priors.update(_NON_ORBITAL_PRIORS)
    priors.update(_STATE_VECTOR_ORBITAL_PRIORS)
    return IndependentPriorReference(priors)


def _run_method(name, model, reference, *, seed, block_n=1024):
    t0 = time.time()
    seed_everything(seed)
    result = run_laps_smc(model, reference, random_state=seed, **_RUN_SETTINGS)
    wall = time.time() - t0

    smc_diag = smc_run_diagnostics(result["sampler"])
    n_like = int(result["sampler"].particles.compute_results()["calls"][-1])

    # Overall bridge-factor ESS: available for *every* reference (only needs
    # .sample()/.log_prob(), the universal ReferenceDensity duck type),
    # unlike the per-block breakdown below which needs block decomposition
    # support -- this is the metric comparable across all 5 methods.
    fresh_u = reference.sample(block_n, rng=np.random.default_rng(seed + 1000))
    fresh_log_reference = np.asarray(reference.log_prob(fresh_u), dtype=float)
    fresh_log_target = np.asarray(model.log_prob_batch(fresh_u), dtype=float)
    h = np.where(
        np.isfinite(fresh_log_target), fresh_log_target - fresh_log_reference, -np.inf,
    )
    ess_over_n_like = float(importance_ess(h) / block_n)

    has_blocks = hasattr(reference, "log_prob_blocks") and hasattr(reference, "block_arrays")
    block_ess_over_n_like = None
    if has_blocks:
        block_diag = bridge_block_diagnostics(model, reference, n=block_n)
        block_ess_over_n_like = float(
            np.mean(list(block_diag["leave_one_block_out_ess"].values())) / block_n
        )

    log_target = np.asarray(model.log_prob_batch(result["samples"]), dtype=float)
    invalid_fraction = float(np.mean(~np.isfinite(log_target)))

    logz, logz_err = result["sampler"].evidence()

    return {
        "method": name,
        "wall_seconds": wall,
        "n_like": n_like,
        "ess_over_n_like": ess_over_n_like,
        "block_ess_over_n_like": block_ess_over_n_like,
        "first_lambda": smc_diag["first_lambda"],
        "rejuvenation_acceptance": smc_diag["rejuvenation_acceptance"],
        "invalid_fraction": invalid_fraction,
        "logz": logz,
        "logz_err": logz_err,
    }


def main():
    event, truth = _roman_fixture()
    context = _roman_context()

    reports = []
    for name, build_model, build_reference, seed in (
        ("A_standard_pocomc_psk",
         lambda: _production_model(event, truth, context), _method_a_reference, 61),
        ("B_legacy_global_student_t",
         lambda: _state_vector_model(event, truth), _method_b_reference, 71),
        ("C_h3_fixed_anchor",
         lambda: _state_vector_model(event, truth), _method_c_reference, 72),
        ("D_standard_kepler_direct",
         lambda: _state_vector_model(event, truth), _method_d_reference, 73),
        ("E_psk_laps",
         lambda: _production_model(event, truth, context), _method_e_reference, 62),
    ):
        model = build_model()
        reference = build_reference(truth)
        try:
            report = _run_method(name, model, reference, seed=seed)
        except Exception as exc:  # noqa: BLE001 -- a single method's failure
            # (e.g. Method C's reference landing with ~zero mass on this
            # event's tightly-fit box priors, an A_SUPPORT_MISMATCH-class
            # failure pocoMC itself raises on rather than silently handling)
            # must not prevent the remaining methods from running.
            report = {"method": name, "error": f"{type(exc).__name__}: {exc}"}
        reports.append(report)
        print(json.dumps(report, indent=2, default=float))

    return reports


if __name__ == "__main__":
    main()
