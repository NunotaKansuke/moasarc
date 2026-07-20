"""Consistency tests for the conditional reference API (H3 Step 1).

Guardrail references (``.note/LAPS-SMC_H3plus_agent_guardrails.md``):

- section 3.1: ``StructuredReference`` expresses ``q0(y, z) = q_LC(y) r(z|y)``
  via a layout plus a conditional block with ``sample_conditioned`` /
  ``log_prob_conditioned``.
- section 3.2: ``sample()`` and ``log_prob()`` MUST describe the same
  normalized distribution.  The listed bug patterns covered here:
  * mixture sampled from all components but log_prob returning only the
    selected component (``test_log_prob_is_full_mixture_not_selected_component``);
  * conditional sample using ``y`` but log_prob evaluated at a fixed
    ``y_hat`` (``test_log_prob_conditioned_depends_on_y`` and
    ``test_structured_log_prob_uses_each_rows_own_y``);
  * a component sampled but missing from log_prob (the normalization and
    sample-frequency tests would both catch a dropped anchor).
- section 3.3: ``log_prob`` is a normalized exact log-density
  (``test_conditional_density_normalizes_to_one`` and the fixed-anchor
  Student-t normalization check).
- section 2.1 / 8.3: extending the independent product to a conditional
  factorization must not change H1 results
  (``test_h1_oracle_regression_through_structured_reference`` reruns the V1
  fixture of ``tests/test_laps_hybrid_ds.py`` -- loaded read-only -- with the
  explicit-DS reference expressed as
  ``StructuredReference(FixedAnchorConditional(...))``).
"""

import importlib.util
import pathlib

import numpy as np
import pytest
from scipy.special import logsumexp

from moasarc.laps import (
    AnchorMixtureConditional,
    BlockLayout,
    FixedAnchorConditional,
    ProductReference,
    ReferencePrior,
    StructuredReference,
    StudentTMixture,
)

from _pocomc_seed import seed_everything


class _GaussianBlock:
    """Minimal duck-typed ReferenceDensity: diagonal Gaussian.

    Deliberately *not* a StudentTMixture, so these tests also prove the
    conditional API only relies on the ``.dim/.sample/.log_prob`` contract.
    """

    def __init__(self, mean, std=1.0):
        self.mean = np.asarray(mean, dtype=float).reshape(-1)
        self.std = np.broadcast_to(np.asarray(std, dtype=float), self.mean.shape).astype(float)
        self.dim = self.mean.shape[0]

    def sample(self, size, rng=None):
        generator = np.random.default_rng(rng)
        return self.mean + self.std * generator.standard_normal((int(size), self.dim))

    def log_prob(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        z = (u - self.mean) / self.std
        return np.sum(-0.5 * z * z - np.log(self.std) - 0.5 * np.log(2.0 * np.pi), axis=1)


# Three well-separated 1-D z anchors: draws are unambiguously classifiable.
_Z_MEANS = (-30.0, 0.0, 30.0)
_Y_ANCHORS = np.array([[-1.0], [0.0], [1.0]])
_BANDWIDTH = 1.0


def _make_mixture_conditional(std=1.0):
    return AnchorMixtureConditional(
        _Y_ANCHORS,
        [_GaussianBlock([m], std) for m in _Z_MEANS],
        bandwidth=_BANDWIDTH,
    )


def _manual_weights(y_scalar):
    """Independent reimplementation of the documented RBF/softmax weights."""
    logits = -0.5 * ((y_scalar - _Y_ANCHORS[:, 0]) / _BANDWIDTH) ** 2
    w = np.exp(logits - logits.max())
    return w / w.sum()


def _manual_log_prob(z_rows, y_scalar, std=1.0):
    """Full-mixture log density, written independently of the implementation."""
    weights = _manual_weights(y_scalar)
    comps = np.stack(
        [_GaussianBlock([m], std).log_prob(z_rows) for m in _Z_MEANS], axis=1
    )
    return logsumexp(np.log(weights)[None, :] + comps, axis=1)


# ---------------------------------------------------------------------------
# sample()/log_prob() consistency (guardrails 3.2, 8.2)
# ---------------------------------------------------------------------------


def test_log_weights_normalize_and_match_manual_formula():
    conditional = _make_mixture_conditional()
    y = np.array([[-1.4], [0.3], [2.0]])
    log_w = conditional.log_weights(y)
    assert log_w.shape == (3, 3)
    # Mixture weights sum to one for every y (guardrails 8.2).
    assert np.exp(log_w).sum(axis=1) == pytest.approx(np.ones(3), abs=1e-12)
    for row, y_scalar in zip(log_w, y[:, 0]):
        assert np.exp(row) == pytest.approx(_manual_weights(y_scalar), abs=1e-12)


def test_sample_frequencies_match_weights():
    """Anchor-draw frequencies at a fixed y match omega(y) within MC error."""
    conditional = _make_mixture_conditional(std=1.0)
    y_scalar = 0.3
    n = 20000
    y = np.full((n, 1), y_scalar)
    draws = conditional.sample_conditioned(y, rng=np.random.default_rng(1234))
    assert draws.shape == (n, 1)
    # Classify each draw by nearest anchor mean (means are 30 sigma apart).
    assignment = np.argmin(np.abs(draws - np.asarray(_Z_MEANS)[None, :]), axis=1)
    freq = np.bincount(assignment, minlength=3) / n
    expected = _manual_weights(y_scalar)
    # Multinomial std <= sqrt(0.25/n) ~ 0.0035; 0.015 is > 4 sigma.
    assert freq == pytest.approx(expected, abs=0.015)
    # First moment of the same draws against the mixture-implied mean.
    assert draws.mean() == pytest.approx(expected @ np.asarray(_Z_MEANS), abs=1.0)


def test_conditional_density_normalizes_to_one():
    """exp(log_prob_conditioned) integrates to 1 over z at several fixed y."""
    conditional = _make_mixture_conditional(std=1.5)
    grid = np.linspace(-60.0, 60.0, 12001)
    for y_scalar in (-1.5, 0.2, 2.0):
        y = np.full((grid.size, 1), y_scalar)
        log_density = conditional.log_prob_conditioned(grid[:, None], y)
        integral = np.trapezoid(np.exp(log_density), grid)
        assert integral == pytest.approx(1.0, abs=1e-4)


def test_fixed_anchor_student_t_density_normalizes_to_one():
    """FixedAnchorConditional inherits normalization from the wrapped block,
    including the wide cover component (guardrails 3.3)."""
    block = StudentTMixture(np.array([0.0]), scales=(1.0, 3.0), df=5.0)
    conditional = FixedAnchorConditional(block)
    # Cover scale is 30; a piecewise grid captures both core and t-tails.
    grid = np.concatenate(
        [
            np.linspace(-5000.0, -50.0, 2000, endpoint=False),
            np.linspace(-50.0, 50.0, 8001, endpoint=False),
            np.linspace(50.0, 5000.0, 2000),
        ]
    )
    y = np.zeros((grid.size, 2))  # arbitrary y: the fixed anchor ignores it
    log_density = conditional.log_prob_conditioned(grid[:, None], y)
    integral = np.trapezoid(np.exp(log_density), grid)
    assert integral == pytest.approx(1.0, abs=1e-2)


def test_log_prob_is_full_mixture_not_selected_component():
    """Guardrails 3.2: never the selected/max-weight component density alone."""
    conditional = _make_mixture_conditional()
    y_scalar = 0.5  # non-degenerate weights over at least two anchors
    weights = _manual_weights(y_scalar)
    assert np.sort(weights)[-2] > 0.1  # the test is vacuous otherwise
    z = np.array([[0.0], [30.0], [-30.0]])
    y = np.full((3, 1), y_scalar)
    log_density = conditional.log_prob_conditioned(z, y)
    assert log_density == pytest.approx(_manual_log_prob(z, y_scalar), abs=1e-10)
    for a, mean in enumerate(_Z_MEANS):
        selected_only = np.log(weights[a]) + _GaussianBlock([mean]).log_prob(z)
        assert not np.allclose(log_density, selected_only, atol=1e-6)


def test_log_prob_conditioned_depends_on_y():
    """The y-dependence trap (guardrails 3.2): evaluating at a fixed y_hat
    instead of each row's own y must be detectably wrong."""
    conditional = _make_mixture_conditional()
    z = np.array([[30.0]])  # right on the third anchor's z density
    near_third = np.array([[1.0]])  # y at the third anchor: high weight
    near_first = np.array([[-1.0]])  # y at the first anchor: low weight
    lp_third = conditional.log_prob_conditioned(z, near_third)
    lp_first = conditional.log_prob_conditioned(z, near_first)
    assert lp_third[0] - lp_first[0] > 0.5
    assert lp_third[0] == pytest.approx(_manual_log_prob(z, 1.0)[0], abs=1e-10)
    assert lp_first[0] == pytest.approx(_manual_log_prob(z, -1.0)[0], abs=1e-10)


def test_structured_log_prob_uses_each_rows_own_y():
    """Full StructuredReference.log_prob on a batch with different y rows must
    use each row's own y; the fixed-y_hat evaluation differs detectably."""
    lc = _GaussianBlock([0.0], std=2.0)
    conditional = _make_mixture_conditional()
    reference = StructuredReference(BlockLayout([0], [1]), lc, conditional)

    y_rows = np.array([1.0, -1.0, 0.0])
    z_rows = np.array([30.0, 30.0, -30.0])
    u = np.column_stack([y_rows, z_rows])

    log_density = reference.log_prob(u)
    expected = lc.log_prob(y_rows[:, None]) + np.concatenate(
        [_manual_log_prob(np.array([[z]]), y) for y, z in zip(y_rows, z_rows)]
    )
    assert log_density == pytest.approx(expected, abs=1e-10)

    # The buggy alternative: conditional always evaluated at y_hat = row 0's y.
    y_hat = y_rows[0]
    buggy = lc.log_prob(y_rows[:, None]) + _manual_log_prob(z_rows[:, None], y_hat)
    assert np.abs(log_density - buggy)[1:].max() > 0.5


def test_structured_sample_and_log_prob_agree_moments():
    """End-to-end sample/log_prob consistency of the mixture conditional:
    conditional moments of sampled z given the sampled y-side anchor weights
    match the density's implied mixture (same omega used in both paths)."""
    lc = _GaussianBlock([0.0], std=1.0)
    conditional = _make_mixture_conditional()
    reference = StructuredReference(BlockLayout([0], [1]), lc, conditional)
    draws = reference.sample(40000, rng=np.random.default_rng(7))
    assert draws.shape == (40000, 2)
    # E[z] = E_y[ omega(y) @ means ]; estimate both sides from the same y draws.
    implied = np.exp(conditional.log_weights(draws[:, :1])) @ np.asarray(_Z_MEANS)
    assert draws[:, 1].mean() == pytest.approx(implied.mean(), abs=1.0)


# ---------------------------------------------------------------------------
# FixedAnchorConditional == ProductReference (H1/H2-compatible degenerate case)
# ---------------------------------------------------------------------------


def test_fixed_anchor_log_prob_bitwise_equals_product_reference():
    rng = np.random.default_rng(0)
    y_block = StudentTMixture(np.array([0.5, -1.0]), scales=(1.0, 3.0), df=5.0)
    z_block = StudentTMixture.from_samples(rng.normal(8.0, 0.5, size=(256, 1)))

    product = ProductReference([([0, 1], y_block), ([2], z_block)])
    structured = StructuredReference(
        BlockLayout([0, 1], [2]), y_block, FixedAnchorConditional(z_block)
    )
    assert structured.dim == product.dim == 3

    u = rng.normal(0.0, 3.0, size=(64, 3))
    # Bitwise identical: both sum the exact same two block log-densities.
    assert np.array_equal(structured.log_prob(u), product.log_prob(u))

    # Same seed handling => identical draws (y block first, then z block).
    s1 = structured.sample(128, rng=np.random.default_rng(42))
    s2 = product.sample(128, rng=np.random.default_rng(42))
    assert np.array_equal(s1, s2)


def test_fixed_anchor_matches_product_reference_interleaved_layout():
    """Non-contiguous layouts scatter/gather identically in both APIs."""
    rng = np.random.default_rng(3)
    y_block = _GaussianBlock([1.0, -2.0], std=(1.0, 2.0))
    z_block = _GaussianBlock([5.0], std=0.7)

    product = ProductReference([([0, 2], y_block), ([1], z_block)])
    structured = StructuredReference(
        BlockLayout([0, 2], [1]), y_block, FixedAnchorConditional(z_block)
    )

    u = rng.normal(0.0, 3.0, size=(50, 3))
    assert np.array_equal(structured.log_prob(u), product.log_prob(u))
    s1 = structured.sample(64, rng=np.random.default_rng(9))
    s2 = product.sample(64, rng=np.random.default_rng(9))
    assert np.array_equal(s1, s2)
    # z draws landed in column 1, y draws in columns (0, 2).
    assert s1[:, 1].mean() == pytest.approx(5.0, abs=0.5)


def test_fixed_anchor_sample_shape_and_moments():
    block = _GaussianBlock([4.0, -1.0], std=(0.5, 2.0))
    conditional = FixedAnchorConditional(block)
    y = np.zeros((5000, 3))
    draws = conditional.sample_conditioned(y, rng=np.random.default_rng(11))
    assert draws.shape == (5000, 2)
    assert draws.mean(axis=0) == pytest.approx([4.0, -1.0], abs=0.1)
    assert draws.std(axis=0) == pytest.approx([0.5, 2.0], rel=0.1)


# ---------------------------------------------------------------------------
# H1 oracle regression through the new API (guardrails 2.1, 8.3)
# ---------------------------------------------------------------------------


def _load_hybrid_ds_fixture_module():
    """Load tests/test_laps_hybrid_ds.py read-only under a private name."""
    path = pathlib.Path(__file__).with_name("test_laps_hybrid_ds.py")
    spec = importlib.util.spec_from_file_location("_hybrid_ds_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # module-level importorskip may skip here
    return module


@pytest.fixture(scope="module")
def h1_structured_result():
    pytest.importorskip("pocomc")
    from moasarc.laps import run_laps_smc

    hd = _load_hybrid_ds_fixture_module()
    y_mode = hd._fit_y_mode()
    y_block = StudentTMixture(y_mode, scales=(1.0, 3.0), df=5.0)
    reference = StructuredReference(
        BlockLayout([0, 1], [2]),
        y_block,
        FixedAnchorConditional(hd._fitted_ds_block(y_mode[0])),
    )
    seed_everything(43)
    result = run_laps_smc(
        hd._build_explicit_model(),
        reference,
        random_state=43,
        **hd._SMC_SETTINGS,
    )
    return hd, reference, result


def test_h1_oracle_regression_through_structured_reference(h1_structured_result):
    """Same fixture, seeds, and tolerances as test_laps_hybrid_ds.py, but with
    the explicit-DS reference expressed through the conditional API."""
    hd, _, result = h1_structured_result
    mean_post, cov_post = hd._analytic_posterior()

    samples = result["samples"]
    weights = result["weights"]
    assert samples.shape[1] == 3
    expl_mean, expl_cov = hd._weighted_mean_cov(samples[:, :2], weights)

    # Identical tolerances to test_v1_y_marginals_match_each_other_and_analytic.
    assert expl_mean == pytest.approx(mean_post, abs=0.25)
    assert expl_cov == pytest.approx(cov_post, abs=0.4)

    ds_mean = weights @ samples[:, 2]
    ds_mean_true = hd._DS_A + hd._DS_B * mean_post[0]
    assert ds_mean == pytest.approx(ds_mean_true, abs=0.25)


def test_h1_structured_reference_log_prob_equals_product_reference(
    h1_structured_result,
):
    """The exact-equivalence guarantee behind the regression: on the H1
    fixture the structured reference's log_prob is bitwise identical to the
    ProductReference used by test_laps_hybrid_ds.py."""
    hd, reference, result = h1_structured_result
    y_mode = hd._fit_y_mode()
    y_block = StudentTMixture(y_mode, scales=(1.0, 3.0), df=5.0)
    product = ProductReference(
        [([0, 1], y_block), ([2], hd._fitted_ds_block(y_mode[0]))]
    )
    samples = result["samples"]
    assert np.array_equal(reference.log_prob(samples), product.log_prob(samples))


# ---------------------------------------------------------------------------
# pocomc_adapter duck-typing
# ---------------------------------------------------------------------------


def test_reference_prior_duck_typing():
    lc = _GaussianBlock([0.0, 1.0], std=1.0)
    reference = StructuredReference(
        BlockLayout([0, 1], [2]), lc, FixedAnchorConditional(_GaussianBlock([5.0]))
    )
    prior = ReferencePrior(reference)
    assert prior.dim == 3
    assert prior.bounds.shape == (3, 2)
    draws = prior.rvs(16)
    assert draws.shape == (16, 3)
    log_density = prior.logpdf(draws)
    assert log_density.shape == (16,)
    assert np.all(np.isfinite(log_density))


def test_reference_prior_duck_typing_with_anchor_mixture():
    lc = _GaussianBlock([0.0], std=1.0)
    reference = StructuredReference(BlockLayout([0], [1]), lc, _make_mixture_conditional())
    prior = ReferencePrior(reference)
    draws = prior.rvs(32)
    assert draws.shape == (32, 2)
    assert np.all(np.isfinite(prior.logpdf(draws)))


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


def test_layout_rejects_overlap():
    with pytest.raises(ValueError, match="duplicated"):
        BlockLayout([0, 1], [1, 2])


def test_layout_rejects_gap():
    with pytest.raises(ValueError, match="missing"):
        BlockLayout([0], [2])


def test_layout_rejects_empty_block():
    with pytest.raises(ValueError, match="at least one"):
        BlockLayout([], [0])


def test_layout_split_rejects_wrong_width():
    layout = BlockLayout([0, 1], [2])
    with pytest.raises(ValueError, match="3 columns"):
        layout.split(np.zeros((4, 2)))


def test_structured_reference_rejects_dim_mismatches():
    layout = BlockLayout([0, 1], [2])
    with pytest.raises(ValueError, match="lc_reference.dim"):
        StructuredReference(layout, _GaussianBlock([0.0]), FixedAnchorConditional(_GaussianBlock([0.0])))
    with pytest.raises(ValueError, match="conditional.dim"):
        StructuredReference(
            layout, _GaussianBlock([0.0, 0.0]), FixedAnchorConditional(_GaussianBlock([0.0, 0.0]))
        )
    # A conditional that declares its y dimension must match the layout too.
    with pytest.raises(ValueError, match="dim_y"):
        StructuredReference(
            layout,
            _GaussianBlock([0.0, 0.0]),
            AnchorMixtureConditional(np.array([[0.0]]), [_GaussianBlock([0.0])]),
        )


def test_anchor_mixture_rejects_bad_construction():
    with pytest.raises(ValueError, match="2-D"):
        AnchorMixtureConditional(np.array([0.0, 1.0]), [_GaussianBlock([0.0])])
    with pytest.raises(ValueError, match="one density per anchor"):
        AnchorMixtureConditional(_Y_ANCHORS, [_GaussianBlock([0.0])])
    with pytest.raises(ValueError, match="same dimension"):
        AnchorMixtureConditional(
            np.array([[0.0], [1.0]]),
            [_GaussianBlock([0.0]), _GaussianBlock([0.0, 0.0])],
        )
    with pytest.raises(ValueError, match="bandwidth"):
        AnchorMixtureConditional(
            np.array([[0.0]]), [_GaussianBlock([0.0])], bandwidth=0.0
        )
    with pytest.raises(ValueError, match="finite"):
        AnchorMixtureConditional(np.array([[np.nan]]), [_GaussianBlock([0.0])])


def test_anchor_mixture_rejects_bad_shapes_at_evaluation():
    conditional = _make_mixture_conditional()
    good_y = np.zeros((4, 1))
    with pytest.raises(ValueError, match="dim_y"):
        conditional.log_weights(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="rows"):
        conditional.log_prob_conditioned(np.zeros((3, 1)), good_y)
    with pytest.raises(ValueError, match="dim"):
        conditional.log_prob_conditioned(np.zeros((4, 2)), good_y)


def test_fixed_anchor_rejects_bad_shapes():
    conditional = FixedAnchorConditional(_GaussianBlock([0.0]))
    with pytest.raises(ValueError, match="rows"):
        conditional.log_prob_conditioned(np.zeros((3, 1)), np.zeros((4, 1)))
    with pytest.raises(ValueError, match="dim"):
        conditional.log_prob_conditioned(np.zeros((4, 2)), np.zeros((4, 1)))
