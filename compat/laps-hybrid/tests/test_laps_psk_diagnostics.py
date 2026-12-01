"""P4-4: design-doc section 9 diagnostics dict + failure classification.

Four pieces, tested at increasing levels of integration:

- ``classify_failure``: pure dict-in/labels-out logic (guardrails-independent
  of gapmoe/pocoMC), covering all three heuristic labels plus the immediate-
  raise ``ANGLE_CONVENTION_ERROR`` path.
- ``smc_run_diagnostics``: pocoMC ``Sampler``-level history (``first_lambda``,
  ``rejuvenation_acceptance``), tested both against a real (tiny) completed
  run and against a malformed stand-in to confirm the best-effort
  ``None``-fallback never raises.
- ``projected_kepler_diagnostics``: re-derives ``projected_kepler.forward``
  from posterior samples directly (not via ``expose_a``/``expose_hk``, which
  are documented incompatible with a real engine), checked against the
  Roman fixture truth anchor plus synthetic out-of-bounds/invalid draws.
- ``run_diagnostics``: the full assembled dict, checked end-to-end against a
  real (tiny) ``run_laps_smc`` call, both with a block-decomposable
  reference (``StructuredReference``) and a bare one (P4-3's
  ``_UnconditionalKeplerReference``-style object) to confirm the
  ``block_pareto_k``/``block_loo_ess`` "not available" fallback.
"""

from __future__ import annotations

import math
from unittest import mock

import numpy as np
import pytest

import moasarc

from moasarc.laps.diagnostics import (
    classify_failure,
    projected_kepler_diagnostics,
    run_diagnostics,
    smc_run_diagnostics,
)
from moasarc.laps.kepler_prior import KeplerPriorBlock
from moasarc.laps.psk import add_psk_orbital_prior

# ---------------------------------------------------------------------------
# classify_failure: pure logic, no gapmoe/pocoMC dependency.
# ---------------------------------------------------------------------------


def test_classify_failure_angle_convention_error_raises_immediately():
    with pytest.raises(RuntimeError, match="ANGLE_CONVENTION_ERROR"):
        classify_failure({}, angle_convention_ok=False)


def test_classify_failure_angle_convention_ok_or_unchecked_never_raises():
    # angle_convention_ok=True or None (the default, "not checked") must
    # never raise, regardless of the rest of the diagnostics dict.
    classify_failure({}, angle_convention_ok=True)
    classify_failure({}, angle_convention_ok=None)
    classify_failure({})


def test_classify_failure_a_support_mismatch():
    below_only = {"a_below_min_fraction": 0.5, "a_above_max_fraction": None}
    assert classify_failure(below_only) == ["A_SUPPORT_MISMATCH"]

    above_only = {"a_below_min_fraction": None, "a_above_max_fraction": 0.4}
    assert classify_failure(above_only) == ["A_SUPPORT_MISMATCH"]

    combined_under_threshold = {"a_below_min_fraction": 0.1, "a_above_max_fraction": 0.1}
    assert classify_failure(combined_under_threshold) == []

    combined_over_threshold = {"a_below_min_fraction": 0.2, "a_above_max_fraction": 0.2}
    assert classify_failure(combined_over_threshold) == ["A_SUPPORT_MISMATCH"]

    neither_present = {"a_below_min_fraction": None, "a_above_max_fraction": None}
    assert classify_failure(neither_present) == []


def test_classify_failure_projection_singularity():
    below = {"near_projection_singularity_fraction": 0.01}
    assert classify_failure(below) == []
    above = {"near_projection_singularity_fraction": 0.5}
    assert classify_failure(above) == ["PROJECTION_SINGULARITY"]
    missing = {"near_projection_singularity_fraction": None}
    assert classify_failure(missing) == []


def test_classify_failure_strong_orbital_likelihood():
    diagnostics = {"block_loo_ess": {"kep": 5.0, "lc": 500.0}}
    assert classify_failure(diagnostics, n=1000) == ["STRONG_ORBITAL_LIKELIHOOD"]

    diagnostics_ok = {"block_loo_ess": {"kep": 900.0, "lc": 500.0}}
    assert classify_failure(diagnostics_ok, n=1000) == []

    # Missing block_loo_ess or n: skip this class silently (not an error).
    assert classify_failure({"block_loo_ess": {"kep": 5.0}}) == []
    assert classify_failure({}, n=1000) == []
    assert classify_failure({"block_loo_ess": {"lc": 5.0}}, n=1000) == []


def test_classify_failure_accepts_the_nested_projected_kepler_wrapper():
    # run_diagnostics(...) returns {"projected_kepler": {...}}; classify_failure
    # must accept either the wrapped or unwrapped form.
    inner = {"near_projection_singularity_fraction": 0.9}
    assert classify_failure({"projected_kepler": inner}) == ["PROJECTION_SINGULARITY"]
    assert classify_failure(inner) == ["PROJECTION_SINGULARITY"]


def test_classify_failure_can_return_multiple_labels():
    diagnostics = {
        "a_below_min_fraction": 0.9,
        "a_above_max_fraction": None,
        "near_projection_singularity_fraction": 0.9,
        "block_loo_ess": {"kep": 1.0},
    }
    labels = classify_failure(diagnostics, n=1000)
    assert set(labels) == {"A_SUPPORT_MISMATCH", "PROJECTION_SINGULARITY", "STRONG_ORBITAL_LIKELIHOOD"}


# ---------------------------------------------------------------------------
# smc_run_diagnostics: pocoMC Sampler history, with a best-effort fallback.
# ---------------------------------------------------------------------------


def test_smc_run_diagnostics_falls_back_to_none_on_malformed_sampler():
    class _BrokenSampler:
        class particles:
            @staticmethod
            def compute_results():
                raise RuntimeError("no history available")

    result = smc_run_diagnostics(_BrokenSampler())
    assert result == {"first_lambda": None, "rejuvenation_acceptance": None}


def test_smc_run_diagnostics_falls_back_to_none_on_missing_keys():
    class _MissingKeysSampler:
        class particles:
            @staticmethod
            def compute_results():
                return {"beta": np.array([0.0, 0.1, 1.0])}  # no "accept"

    result = smc_run_diagnostics(_MissingKeysSampler())
    assert result == {"first_lambda": None, "rejuvenation_acceptance": None}


def test_smc_run_diagnostics_extracts_first_lambda_and_acceptance():
    class _FakeSampler:
        class particles:
            @staticmethod
            def compute_results():
                return {
                    "beta": np.array([0.0, 0.0, 0.02, 0.02, 1.0, 1.0]),
                    "accept": np.array([np.nan, np.nan, 0.4, 0.4, 0.6, 0.6]),
                }

    result = smc_run_diagnostics(_FakeSampler())
    assert result["first_lambda"] == pytest.approx(0.02)
    assert result["rejuvenation_acceptance"] == pytest.approx(0.6)


def test_smc_run_diagnostics_against_a_real_pocomc_run():
    pytest.importorskip("pocomc")
    from moasarc.laps.pocomc_adapter import run_laps_smc
    from _pocomc_seed import seed_everything

    model = moasarc.Model()
    model.param("h", moasarc.Uniform(-1.0, 1.0))
    model.param("k", moasarc.Uniform(-1.0, 1.0))
    model.param("cos_i", moasarc.Uniform(-1.0, 1.0))
    model.param("mean_longitude", moasarc.Uniform(-math.pi, math.pi))
    add_psk_orbital_prior(model, e_max=0.95)

    class _Reference:
        dim = 4

        def __init__(self):
            self._block = KeplerPriorBlock(e_max=0.95)

        def sample(self, size, rng=None):
            return self._block.sample_conditioned(np.zeros((int(size), 1)), rng=rng)

        def log_prob(self, u):
            u = np.atleast_2d(u)
            return self._block.log_prob_conditioned(u, np.zeros((u.shape[0], 1)))

    seed_everything(41)
    result = run_laps_smc(
        model, _Reference(), n_total=128, n_evidence=0, progress=False,
        n_effective=64, n_active=32, precondition=False, random_state=41,
    )
    diag = smc_run_diagnostics(result["sampler"])
    assert diag["first_lambda"] is None or 0.0 < diag["first_lambda"] <= 1.0
    assert diag["rejuvenation_acceptance"] is None or 0.0 <= diag["rejuvenation_acceptance"] <= 1.0


# ---------------------------------------------------------------------------
# projected_kepler_diagnostics: requires gapmoe.orbit.projected_kepler.
# ---------------------------------------------------------------------------

# A bare module-level pytest.importorskip would skip this *entire file*
# during collection (including the gapmoe-independent tests above) -- this
# file deliberately mixes both, unlike other test files here where every
# test needs gapmoe, so each test/helper below imports lazily instead.
def _gapmoe_orbit():
    return pytest.importorskip(
        "gapmoe.orbit.projected_kepler",
        reason="requires gapmoe branch laps-orbit-proposal on PYTHONPATH",
    )


_PARAM_NAMES = ["log_s", "h", "k", "cos_i", "mean_longitude"]
_PSK_TRUTH = dict(
    log_s=0.19885085874516517,
    h=-0.177639449,
    k=-0.493175402,
    cos_i=-0.00121290856386,
    mean_longitude=-2.873162712,
)


def _context():
    gapmoe_orbit = _gapmoe_orbit()
    return gapmoe_orbit.OrbitalContext(
        total_mass=0.1193778895867335,
        einstein_radius_physical=1.0664296071010675,
        proper_motion_pa=None,
        reference_epoch=0.0,
    )


def _true_a():
    gapmoe_orbit = _gapmoe_orbit()
    state = gapmoe_orbit.ProjectedKeplerState(
        log_s=_PSK_TRUTH["log_s"], projected_pa=0.0, h=_PSK_TRUTH["h"],
        k=_PSK_TRUTH["k"], cos_i=_PSK_TRUTH["cos_i"],
        mean_longitude=_PSK_TRUTH["mean_longitude"],
    )
    return float(gapmoe_orbit.forward(state, _context()).a)


def _truth_row():
    return [_PSK_TRUTH[name] for name in _PARAM_NAMES]


def test_projected_kepler_diagnostics_all_truth_draws_are_valid_and_in_bounds():
    a_true = _true_a()
    n = 64
    samples = np.tile(_truth_row(), (n, 1))
    weights = np.ones(n)

    result = projected_kepler_diagnostics(
        _PARAM_NAMES, samples, weights, context=_context(),
        a_min=a_true * 0.5, a_max=a_true * 2.0,
    )
    assert result["invalid_fraction"] == pytest.approx(0.0)
    assert result["a_below_min_fraction"] == pytest.approx(0.0)
    assert result["a_above_max_fraction"] == pytest.approx(0.0)
    assert result["near_projection_singularity_fraction"] == pytest.approx(0.0)
    for key in ("e_summary", "a_summary", "rs_summary", "gamma_summary"):
        summary = result[key]
        assert summary["finite_fraction"] == pytest.approx(1.0)
        assert math.isfinite(summary["mean"])
    assert result["a_summary"]["mean"] == pytest.approx(a_true, rel=1.0e-6)


def test_projected_kepler_diagnostics_a_bounds_are_none_when_not_requested():
    samples = np.tile(_truth_row(), (8, 1))
    weights = np.ones(8)
    result = projected_kepler_diagnostics(
        _PARAM_NAMES, samples, weights, context=_context(),
    )
    assert result["a_below_min_fraction"] is None
    assert result["a_above_max_fraction"] is None


def test_projected_kepler_diagnostics_reports_out_of_bounds_a():
    a_true = _true_a()
    n = 32
    samples = np.tile(_truth_row(), (n, 1))
    weights = np.ones(n)
    # a_min/a_max window that excludes the truth entirely.
    result = projected_kepler_diagnostics(
        _PARAM_NAMES, samples, weights, context=_context(),
        a_min=a_true * 1.5, a_max=a_true * 5.0,
    )
    assert result["a_below_min_fraction"] == pytest.approx(1.0)
    assert result["a_above_max_fraction"] == pytest.approx(0.0)


def test_projected_kepler_diagnostics_reports_invalid_fraction_for_bad_eccentricity():
    # h, k with e = h**2 + k**2 >= 1 is an unbound (invalid) orbit.
    n = 16
    samples = np.zeros((n, 5))
    samples[:, 0] = _PSK_TRUTH["log_s"]  # log_s
    samples[:, 1] = 0.9  # h
    samples[:, 2] = 0.9  # k: e = 1.62 >= 1, invalid
    samples[:, 3] = _PSK_TRUTH["cos_i"]
    samples[:, 4] = _PSK_TRUTH["mean_longitude"]
    weights = np.ones(n)

    result = projected_kepler_diagnostics(
        _PARAM_NAMES, samples, weights, context=_context(), strict=False,
    )
    assert result["invalid_fraction"] == pytest.approx(1.0)


def test_projected_kepler_diagnostics_weights_the_fractions_and_summaries():
    a_true = _true_a()
    good_row = _truth_row()
    bad_row = list(good_row)
    bad_row[1], bad_row[2] = 0.9, 0.9  # invalid eccentricity
    samples = np.array([good_row] * 3 + [bad_row] * 1)
    # Heavily downweight the single bad row.
    weights = np.array([1.0, 1.0, 1.0, 1.0e-6])

    result = projected_kepler_diagnostics(
        _PARAM_NAMES, samples, weights, context=_context(), strict=False,
    )
    assert result["invalid_fraction"] == pytest.approx(1.0e-6 / (3.0 + 1.0e-6), rel=1.0e-3)


def test_projected_kepler_diagnostics_near_projection_singularity_via_mocked_forward():
    # Triggering a genuine near-singular projection (Xi ~ 0) needs
    # fragile edge-on orbital-geometry crafting; mock `forward` instead for
    # direct control over `a` vs `s*R_E` -- the only inputs the
    # near_projection_singularity_fraction proxy actually looks at.
    gapmoe_orbit = _gapmoe_orbit()
    n = 3
    samples = np.tile(_truth_row(), (n, 1))
    weights = np.ones(n)
    s = math.exp(_PSK_TRUTH["log_s"])
    scale = s * _context().einstein_radius_physical

    class _FakeResult:
        valid = np.array([True, True, True])
        a = np.array([scale, scale * 1.0e6, scale * 2.0])
        e = np.array([0.1, 0.1, 0.1])
        rs = np.array([0.0, 0.0, 0.0])
        gamma1 = np.array([0.1, 0.1, 0.1])
        gamma2 = np.array([0.1, 0.1, 0.1])
        gamma3 = np.array([0.1, 0.1, 0.1])

    with mock.patch.object(gapmoe_orbit, "forward", return_value=_FakeResult()):
        result = projected_kepler_diagnostics(
            _PARAM_NAMES, samples, weights, context=_context(),
            projection_singularity_scale=1.0e4,
        )
    assert result["near_projection_singularity_fraction"] == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# run_diagnostics: the full assembled dict.
# ---------------------------------------------------------------------------


class _UnconditionalKeplerReference:
    """Bare (non-block-decomposable) reference over the full 5 PSK
    coordinates (log_s, h, k, cos_i, mean_longitude): log_s gets an
    independent flat component matching its Uniform(-3, 3) prior,
    ``KeplerPriorBlock`` covers the remaining 4 -- mirrors
    test_laps_psk_production_run.py's toy-test helper, extended with log_s
    since projected_kepler_diagnostics/run_diagnostics need it present in
    ``param_names`` to re-derive ``forward()``.
    """

    def __init__(self, e_max, *, log_s_bound=3.0):
        self._block = KeplerPriorBlock(e_max=e_max)
        self._log_s_bound = float(log_s_bound)
        self.dim = self._block.dim + 1

    def sample(self, size, rng=None):
        size = int(size)
        generator = np.random.default_rng(rng)
        log_s = generator.uniform(-self._log_s_bound, self._log_s_bound, size)
        y = np.zeros((size, 1))
        rest = self._block.sample_conditioned(y, rng=generator)
        return np.concatenate([log_s[:, None], rest], axis=1)

    def log_prob(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        log_s, rest = u[:, 0], u[:, 1:]
        y = np.zeros((u.shape[0], 1))
        log_s_density = -math.log(2.0 * self._log_s_bound)
        valid_log_s = np.abs(log_s) <= self._log_s_bound
        return np.where(
            valid_log_s, log_s_density + self._block.log_prob_conditioned(rest, y), -np.inf,
        )


def _toy_model(e_max):
    model = moasarc.Model()
    model.param("log_s", moasarc.Uniform(-3.0, 3.0))
    model.param("h", moasarc.Uniform(-1.0, 1.0))
    model.param("k", moasarc.Uniform(-1.0, 1.0))
    model.param("cos_i", moasarc.Uniform(-1.0, 1.0))
    model.param("mean_longitude", moasarc.Uniform(-math.pi, math.pi))
    add_psk_orbital_prior(model, e_max=e_max)
    return model


def test_run_diagnostics_schema_and_bare_reference_fallback():
    pytest.importorskip("pocomc")
    from moasarc.laps.pocomc_adapter import run_laps_smc
    from _pocomc_seed import seed_everything

    model = _toy_model(0.95)
    reference = _UnconditionalKeplerReference(0.95)

    seed_everything(51)
    result = run_laps_smc(
        model, reference, n_total=128, n_evidence=0, progress=False,
        n_effective=64, n_active=32, precondition=False, random_state=51,
    )

    diagnostics = run_diagnostics(model, reference, result, context=_context())
    orbital = diagnostics["projected_kepler"]
    expected_keys = {
        "invalid_fraction", "a_below_min_fraction", "a_above_max_fraction",
        "near_projection_singularity_fraction", "e_summary", "a_summary",
        "rs_summary", "gamma_summary", "first_lambda", "block_pareto_k",
        "block_loo_ess", "rejuvenation_acceptance",
    }
    assert set(orbital) == expected_keys
    # This toy model's target is exactly KeplerPriorBlock (P4-1's "z is
    # free"), so every draw is a valid bound orbit under the Roman
    # context's scale.
    assert orbital["invalid_fraction"] == pytest.approx(0.0)
    # _UnconditionalKeplerReference has no log_prob_blocks/block_arrays, so
    # the block-decomposition entries must come back None, not raise.
    assert orbital["block_pareto_k"] is None
    assert orbital["block_loo_ess"] is None


def test_run_diagnostics_with_a_block_decomposable_reference():
    pytest.importorskip("pocomc")
    from moasarc.laps.pocomc_adapter import run_laps_smc
    from moasarc.laps.reference import StudentTMixture
    from moasarc.laps.structured import BlockLayout, StructuredReference
    from _pocomc_seed import seed_everything

    model = moasarc.Model()
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.param("log_s", moasarc.Uniform(-3.0, 3.0))
    model.param("h", moasarc.Uniform(-1.0, 1.0))
    model.param("k", moasarc.Uniform(-1.0, 1.0))
    model.param("cos_i", moasarc.Uniform(-1.0, 1.0))
    model.param("mean_longitude", moasarc.Uniform(-math.pi, math.pi))
    add_psk_orbital_prior(model, e_max=0.95)

    # y = (slope, log_s) -- log_s belongs to the light-curve/scale block per
    # plan section 6.1, same convention test_laps_psk_q0_composition.py uses.
    lc_reference = StudentTMixture.from_samples(
        np.stack(
            [
                np.random.default_rng(0).normal(size=1024),
                np.random.default_rng(1).normal(size=1024),
            ],
            axis=1,
        ),
        df=5.0,
    )
    layout = BlockLayout(y_indices=[0, 1], z_indices=[2, 3, 4, 5])
    reference = StructuredReference(layout, lc_reference, KeplerPriorBlock(e_max=0.95))

    seed_everything(52)
    result = run_laps_smc(
        model, reference, n_total=128, n_evidence=0, progress=False,
        n_effective=64, n_active=32, precondition=False, random_state=52,
    )

    diagnostics = run_diagnostics(model, reference, result, context=_context(), block_n=256)
    orbital = diagnostics["projected_kepler"]
    assert orbital["block_pareto_k"] is not None
    assert orbital["block_loo_ess"] is not None
    assert set(orbital["block_pareto_k"]) == {"lc", "conditional"}
    assert set(orbital["block_loo_ess"]) == {"lc", "conditional"}

    labels = classify_failure(diagnostics, n=256)
    assert isinstance(labels, list)
