"""Anchor-dependence measurement + anchor-mixture upgrade path (H3 Step 3).

Guardrails coverage (``.note/LAPS-SMC_H3plus_agent_guardrails.md``):

- 4.3 steps 1-4 / 2.1: multiple ``y`` points from the ``q_LC`` footprint,
  conditional samples at each, cross-anchor residual measurement, and the
  systematic-y-dependence decision (``recommend_anchor_mixture``);
- 10 Step 3: measurement + anchor mixture only, no conditional flow;
- 8.2-style sample/log_prob consistency for the assembled
  ``AnchorMixtureConditional`` inside a ``StructuredReference``.

Three layers:

1. **Closed form** (DS toy of ``tests/test_laps_hybrid_ds.py``): the
   conditional ``DS | y1 ~ Normal(A + B*y1, S)`` makes the cross residual
   analytic -- ``E_{z~N(m_b,S)}[log N(z; m_a, S) - log N(z; m_b, S)] =
   -(m_a - m_b)^2 / (2 S^2)`` with ``m_a = A + B*y_a`` -- so the measurement
   utility's numbers can be checked against a known answer.
2. **Upgrade path**: ``build_anchor_mixture`` on the same toy must beat the
   single fixed-anchor reference at an intermediate ``y`` and remain a
   consistent normalized conditional inside ``StructuredReference``.
3. **Orbit fixture** (skip-guarded like ``tests/test_laps_orbit_block.py``):
   the measurement runs end-to-end on gapmoe's conditional orbit-completion
   sampler.  The fixture's ``y``-likelihood is tight (t0 sigma ~ 0.05, u0
   sigma ~ 0.01), so anchor dependence across that footprint is expected to
   be negligible and ``recommend_anchor_mixture`` False.
"""

import numpy as np
import pytest

from moasarc.laps import (
    AnchorMixtureConditional,
    BlockLayout,
    StructuredReference,
    StudentTMixture,
    build_anchor_mixture,
    measure_anchor_dependence,
)

# Same constants as tests/test_laps_hybrid_ds.py: DS | y1 ~ N(A + B*y1, S).
_DS_A = 8.0
_DS_B = 0.6
_DS_S = 0.5

# Anchors spread over y1: adjacent conditional means differ by B * 2 = 1.2,
# i.e. 2.4 conditional widths -- far larger than the conditional's own width.
_Y_ANCHORS = np.array([[-2.0], [0.0], [2.0]])


def _ds_conditional_sampler(y_row, n, rng):
    """The known conditional of the DS toy, in the sampler protocol."""
    return rng.normal(_DS_A + _DS_B * float(y_row[0]), _DS_S, size=int(n))[:, None]


class _GaussianFit:
    """Moment-fitted diagonal Gaussian reference (duck-typed ReferenceDensity).

    Used in the closed-form test so the measured residual can be compared to
    the analytic Gaussian value without Student-t tail corrections.
    """

    def __init__(self, draws):
        draws = np.asarray(draws, dtype=float)
        self.mean = draws.mean(axis=0)
        self.std = draws.std(axis=0)
        self.dim = draws.shape[1]

    def sample(self, size, rng=None):
        generator = np.random.default_rng(rng)
        return self.mean + self.std * generator.standard_normal((int(size), self.dim))

    def log_prob(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        z = (u - self.mean) / self.std
        return np.sum(-0.5 * z * z - np.log(self.std) - 0.5 * np.log(2.0 * np.pi), axis=1)


def _student_t_factory(y_row, draws):
    """The production-style factory: StudentTMixture fit of the draws."""
    del y_row
    return StudentTMixture.from_samples(draws, df=5.0, scales=(1.0, 3.0))


# ---------------------------------------------------------------------------
# 1. Closed-form recovery on the DS toy (guardrails 4.3 steps 1-3)
# ---------------------------------------------------------------------------


def test_cross_residual_matches_analytic_gaussian_value():
    result = measure_anchor_dependence(
        anchors=_Y_ANCHORS,
        conditional_sampler=_ds_conditional_sampler,
        reference_factory=lambda y, d: _GaussianFit(d),
        n=4096,
        rng=0,
    )

    mean = result["cross_residual_mean"]
    q90 = result["cross_residual_q90"]
    assert mean.shape == q90.shape == (3, 3)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(q90))
    # Diagonal is 0 by construction: same reference, same draws.
    assert np.diag(mean) == pytest.approx(np.zeros(3), abs=0.0)
    assert np.diag(q90) == pytest.approx(np.zeros(3), abs=0.0)

    # Analytic value: E_{z~N(m_b,S)}[log N(z;m_a,S) - log N(z;m_b,S)]
    #               = -(m_a - m_b)^2 / (2 S^2),  m_a = A + B*y_a.
    means = _DS_A + _DS_B * _Y_ANCHORS[:, 0]
    expected = -np.subtract.outer(means, means) ** 2 / (2.0 * _DS_S**2)
    for a in range(3):
        for b in range(3):
            if a == b:
                continue
            assert mean[a, b] == pytest.approx(expected[a, b], rel=0.1), (a, b)
            # Magnitude tail is at least as large as the (negative) mean says.
            assert q90[a, b] > 0.0

    # Off-diagonal residual magnitude grows with anchor separation.
    assert abs(mean[0, 1]) < abs(mean[0, 2])
    assert abs(mean[2, 1]) < abs(mean[2, 0])

    # The worst pair is the widest separation: (-2, +2) in either order,
    # ~11.5 nats >> the documented 3-nat default threshold.
    assert set(result["max_offdiag_pair"]) == {0, 2}
    assert result["max_offdiag_mean_residual"] == pytest.approx(
        abs(expected[0, 2]), rel=0.1
    )
    assert result["recommend_anchor_mixture"] is True
    assert result["threshold_nats"] == 3.0
    assert [meta["n_draws"] for meta in result["per_anchor"]] == [4096] * 3


def test_recommendation_false_for_nearly_coincident_anchors():
    result = measure_anchor_dependence(
        anchors=np.array([[0.0], [0.02], [0.04]]),
        conditional_sampler=_ds_conditional_sampler,
        reference_factory=lambda y, d: _GaussianFit(d),
        n=4096,
        rng=1,
    )
    # Conditional means move by at most B * 0.04 = 0.024 << S: the fixed
    # anchor is essentially exact, far below the 3-nat guideline.
    assert result["max_offdiag_mean_residual"] < 0.5
    assert result["recommend_anchor_mixture"] is False


def test_threshold_is_a_tunable_keyword():
    result = measure_anchor_dependence(
        anchors=_Y_ANCHORS,
        conditional_sampler=_ds_conditional_sampler,
        reference_factory=lambda y, d: _GaussianFit(d),
        n=1024,
        rng=2,
        threshold_nats=100.0,
    )
    # ~11.5 nats measured, but the caller's own guideline is 100 nats.
    assert result["recommend_anchor_mixture"] is False
    assert result["threshold_nats"] == 100.0


def test_measure_validates_inputs():
    with pytest.raises(ValueError, match="at least 2"):
        measure_anchor_dependence(
            anchors=np.array([[0.0]]),
            conditional_sampler=_ds_conditional_sampler,
            reference_factory=lambda y, d: _GaussianFit(d),
        )
    with pytest.raises(ValueError, match="finite"):
        measure_anchor_dependence(
            anchors=np.array([[np.nan], [0.0]]),
            conditional_sampler=_ds_conditional_sampler,
            reference_factory=lambda y, d: _GaussianFit(d),
        )
    with pytest.raises(ValueError, match="threshold_nats"):
        measure_anchor_dependence(
            anchors=_Y_ANCHORS,
            conditional_sampler=_ds_conditional_sampler,
            reference_factory=lambda y, d: _GaussianFit(d),
            threshold_nats=0.0,
        )


# ---------------------------------------------------------------------------
# 2. Upgrade path: build_anchor_mixture (guardrails 4.3 step 4)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ds_anchor_mixture():
    mixture = build_anchor_mixture(
        _Y_ANCHORS,
        _ds_conditional_sampler,
        _student_t_factory,
        bandwidth=1.0,
        n=2048,
        rng=3,
    )
    assert isinstance(mixture, AnchorMixtureConditional)
    return mixture


def test_anchor_mixture_beats_fixed_anchor_at_intermediate_y(ds_anchor_mixture):
    """Mean log-score on fresh conditional draws at y=1.5: the y-aware
    mixture must beat the single fixed-anchor (y_hat=0) reference."""
    rng = np.random.default_rng(4)
    y_star = 1.5
    fresh = _ds_conditional_sampler(np.array([y_star]), 4096, rng)
    y_rows = np.full((fresh.shape[0], 1), y_star)

    # The fixed-anchor baseline: same factory, same draw budget, anchored at
    # y_hat = 0 (the DS toy's mode-anchored MVP of test_laps_hybrid_ds.py).
    fixed_density = _student_t_factory(
        np.array([0.0]), _ds_conditional_sampler(np.array([0.0]), 2048, rng)
    )

    mixture_score = float(
        np.mean(ds_anchor_mixture.log_prob_conditioned(fresh, y_rows))
    )
    fixed_score = float(np.mean(fixed_density.log_prob(fresh)))
    improvement = mixture_score - fixed_score
    # Analytic Gaussian gap is ~1.1 nats; Student-t tails and the softmax
    # weight spread eat some of it, but the improvement must be clearly > 0.
    assert improvement > 0.3, (mixture_score, fixed_score)


def test_structured_reference_with_built_mixture_is_consistent(ds_anchor_mixture):
    """Sample/log_prob consistency (guardrails 3.2/3.3), in the style of
    tests/test_laps_structured_reference.py."""
    # Conditional density normalizes to 1 over z at several fixed y.  The
    # widest fitted component is the from_samples cover
    # (10 * max(scales) * base_scale ~ 12), so a piecewise grid over
    # +-1500 captures core and df=5 tails.
    grid = np.concatenate(
        [
            np.linspace(-1500.0, -40.0, 2000, endpoint=False),
            np.linspace(-40.0, 60.0, 10001, endpoint=False),
            np.linspace(60.0, 1500.0, 2000),
        ]
    )
    for y_scalar in (-1.5, 0.0, 1.5):
        y = np.full((grid.size, 1), y_scalar)
        log_density = ds_anchor_mixture.log_prob_conditioned(grid[:, None], y)
        integral = np.trapezoid(np.exp(log_density), grid)
        assert integral == pytest.approx(1.0, abs=1e-2), y_scalar

    # Full StructuredReference: sampled moments match the density's implied
    # mixture (same omega used in both paths).
    y_block = StudentTMixture(
        np.array([0.0]), scales=(1.0, 3.0), df=5.0, base_scale=np.array([1.5])
    )
    reference = StructuredReference(BlockLayout([0], [1]), y_block, ds_anchor_mixture)
    draws = reference.sample(20000, rng=np.random.default_rng(5))
    assert draws.shape == (20000, 2)
    assert np.all(np.isfinite(reference.log_prob(draws)))

    centers = np.array([d.center[0] for d in ds_anchor_mixture.densities])
    implied = np.exp(ds_anchor_mixture.log_weights(draws[:, :1])) @ centers
    assert draws[:, 1].mean() == pytest.approx(implied.mean(), abs=0.3)


# ---------------------------------------------------------------------------
# 3. Orbit fixture (skip-guarded like tests/test_laps_orbit_block.py)
# ---------------------------------------------------------------------------

_orbit_proposal = None
try:  # same guard chain as test_laps_orbit_block.py, without failing collection
    import gapmoe  # noqa: F401
    from gapmoe.param_types import _orbit_proposal  # type: ignore[no-redef]
except ImportError:
    pass

_CONTEXT = {"thS": 0.5, "vEarth": (28.0, -3.0)}
_FIXED_NON_ORBIT = {
    "tE": 50.0, "rho": 0.005, "q": 0.1, "s": 1.0, "alpha": 0.5,
    "piEN": 0.1, "piEE": 0.05,
}
# Three (t0, u0) anchors across the y-block footprint of
# test_laps_orbit_block.py (y reference base scales 0.05 / 0.01, widest
# component scale x3): +-2 wide-component sigmas around the anchor.
_ORBIT_Y_ANCHORS = np.array(
    [[7999.9, 0.08], [8000.0, 0.10], [8000.1, 0.12]]
)


@pytest.mark.skipif(
    _orbit_proposal is None,
    reason="needs gapmoe branch laps-orbit-proposal on PYTHONPATH",
)
def test_orbit_anchor_dependence_is_negligible_across_footprint():
    def conditional_sampler(y_row, n, rng):
        fixed = {
            **_FIXED_NON_ORBIT,
            "t0": float(y_row[0]),
            "u0": float(y_row[1]),
        }
        completion = _orbit_proposal.sample_orbit_completion(
            fixed=fixed, context=_CONTEXT, n=int(n), rng=rng
        )
        return completion.draws

    result = measure_anchor_dependence(
        anchors=_ORBIT_Y_ANCHORS,
        conditional_sampler=conditional_sampler,
        reference_factory=lambda y, d: StudentTMixture.from_samples(
            d, df=5.0, scales=(1.0, 2.0)
        ),
        n=1024,
        rng=6,
    )

    assert np.all(np.isfinite(result["cross_residual_mean"]))
    assert np.all(np.isfinite(result["cross_residual_q90"]))
    assert all(meta["n_draws"] >= 2 for meta in result["per_anchor"])

    print(
        "\norbit anchor dependence: max_offdiag_mean_residual="
        f"{result['max_offdiag_mean_residual']:.4f} nats at pair "
        f"{result['max_offdiag_pair']}, recommend_anchor_mixture="
        f"{result['recommend_anchor_mixture']}"
    )
    print("cross_residual_mean:\n", result["cross_residual_mean"])

    # Honest expectation for this synthetic fixture: the y-likelihood is
    # tight (t0 sigma ~ 0.05, u0 sigma ~ 0.01), so a +-0.1 / +-0.02 shift in
    # (t0, u0) barely moves the conditional orbit completion; the fixed
    # anchor is adequate and no mixture is recommended.
    assert result["recommend_anchor_mixture"] is False
    assert result["max_offdiag_mean_residual"] < 3.0
