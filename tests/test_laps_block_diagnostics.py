"""Tests for H4-1 per-block bridge diagnostics.

Covers Task A (``log_prob_blocks``/``block_arrays`` accessors on
``ProductReference`` and ``StructuredReference``) and Task B
(``moasarc.laps.diagnostics.bridge_block_diagnostics``), per
``.note/LAPS-SMC_H3plus_agent_guardrails.md`` section 6.2.

The H1-style toy model is reconstructed inline (a minimal version of
``tests/test_laps_hybrid_ds.py``'s ``_build_explicit_model``/``_fitted_ds_block``/
``bad_ds`` pattern) rather than imported, so this file has no dependency on
pocoMC (``bridge_block_diagnostics`` only calls ``model.log_prob_batch``, never
pocoMC) and is robust to that file's fixtures changing.
"""

import numpy as np
import pytest

import moasarc
from moasarc.laps import (
    BlockLayout,
    FixedAnchorConditional,
    ProductReference,
    StructuredReference,
    StudentTMixture,
    bridge_block_diagnostics,
)

# ---------------------------------------------------------------------------
# Task A: log_prob_blocks / block_arrays sum-exactly-to-log_prob tests
# ---------------------------------------------------------------------------


def _make_student_t(dim, center_value, scale_value, seed):
    return StudentTMixture(
        np.full(dim, center_value),
        scales=(1.0, 3.0),
        df=5.0,
        base_scale=np.full(dim, scale_value),
        cover_weight=0.05,
    )


def test_product_reference_log_prob_blocks_sums_to_log_prob():
    block_a = _make_student_t(2, 0.0, 1.0, seed=1)
    block_b = _make_student_t(1, 5.0, 2.0, seed=2)
    reference = ProductReference([([0, 1], block_a), ([2], block_b)])

    rng = np.random.default_rng(0)
    u = reference.sample(64, rng=rng)

    blocks = reference.log_prob_blocks(u)
    assert set(blocks.keys()) == {"block0", "block1"}
    total = sum(blocks.values())
    np.testing.assert_allclose(total, reference.log_prob(u), rtol=0, atol=1e-12)

    # block_arrays feeds exactly what log_prob_blocks/log_prob consumed.
    arrays = reference.block_arrays(u)
    np.testing.assert_array_equal(arrays["block0"], u[:, [0, 1]])
    np.testing.assert_array_equal(arrays["block1"], u[:, [2]])
    np.testing.assert_allclose(
        block_a.log_prob(arrays["block0"]), blocks["block0"], rtol=0, atol=1e-12
    )


def test_product_reference_custom_names_backward_compatible():
    block_a = _make_student_t(1, 0.0, 1.0, seed=1)
    block_b = _make_student_t(1, 3.0, 1.0, seed=2)

    # Default names still work unchanged.
    default_ref = ProductReference([([0], block_a), ([1], block_b)])
    assert default_ref.block_names == ["block0", "block1"]

    # Optional names= kwarg, backward compatible (positional call unaffected).
    named_ref = ProductReference([([0], block_a), ([1], block_b)], names=["y", "z"])
    assert named_ref.block_names == ["y", "z"]

    u = named_ref.sample(16, rng=np.random.default_rng(1))
    blocks = named_ref.log_prob_blocks(u)
    assert set(blocks.keys()) == {"y", "z"}
    np.testing.assert_allclose(sum(blocks.values()), named_ref.log_prob(u), rtol=0, atol=1e-12)

    with pytest.raises(ValueError):
        ProductReference([([0], block_a), ([1], block_b)], names=["only_one"])
    with pytest.raises(ValueError):
        ProductReference([([0], block_a), ([1], block_b)], names=["dup", "dup"])


def test_structured_reference_log_prob_blocks_sums_to_log_prob():
    layout = BlockLayout(y_indices=[0, 1], z_indices=[2])
    lc_reference = _make_student_t(2, 0.0, 1.0, seed=3)
    z_density = _make_student_t(1, 1.0, 0.5, seed=4)
    conditional = FixedAnchorConditional(z_density)
    reference = StructuredReference(layout, lc_reference, conditional)

    rng = np.random.default_rng(2)
    u = reference.sample(64, rng=rng)

    blocks = reference.log_prob_blocks(u)
    assert set(blocks.keys()) == {"lc", "conditional"}
    total = blocks["lc"] + blocks["conditional"]
    np.testing.assert_allclose(total, reference.log_prob(u), rtol=0, atol=1e-12)

    arrays = reference.block_arrays(u)
    np.testing.assert_array_equal(arrays["lc"], u[:, [0, 1]])
    np.testing.assert_array_equal(arrays["conditional"], u[:, [2]])


# ---------------------------------------------------------------------------
# Task B: bridge_block_diagnostics, H1-style toy (minimal inline reconstruction
# of tests/test_laps_hybrid_ds.py's explicit-DS model).
# ---------------------------------------------------------------------------

_LIKE_MEAN = np.array([1.0, -0.5])
_LIKE_COV = np.array([[1.0, 0.8], [0.8, 2.0]])
_PRIOR_STD = 3.0

_GAL_MEAN = 0.5
_GAL_STD = 1.5
_DS_A = 8.0
_DS_B = 0.6
_DS_S = 0.5
_DS_BOX = 100.0


def _log_normal(value, mean, std):
    z = (np.asarray(value, dtype=float) - mean) / std
    return -0.5 * z * z - np.log(std) - 0.5 * np.log(2.0 * np.pi)


class _JointGalacticProvider:
    """p(y1, DS) = N(y1; GM, GS^2) * N(DS; A + B*y1, S^2), a stand-in for
    gapmoe's joint physical density (same fixture as test_laps_hybrid_ds.py)."""

    names = ("y1", "DS")

    def log_density(self, theta, *, context=None, magnitudes=None):
        y1, ds = theta
        return float(
            _log_normal(y1, _GAL_MEAN, _GAL_STD)
            + _log_normal(ds, _DS_A + _DS_B * y1, _DS_S)
        )


def _build_toy_model():
    model = moasarc.Model()
    model.param("y1", moasarc.Normal(0.0, _PRIOR_STD))
    model.param("y2", moasarc.Normal(0.0, _PRIOR_STD))
    model.param("DS", moasarc.Uniform(-_DS_BOX, _DS_BOX))
    model.galactic_prior(_JointGalacticProvider())
    precision = np.linalg.inv(_LIKE_COV)

    @model.likelihood
    def correlated_gaussian(y1, y2):
        delta = np.array([y1, y2]) - _LIKE_MEAN
        return -0.5 * float(delta @ precision @ delta)

    return model


def _analytic_posterior():
    """Closed-form (y1, y2) posterior, shared by both routes (same formula as
    tests/test_laps_hybrid_ds.py's ``_analytic_posterior``): everything here
    is Gaussian, so the posterior mode/mean has a closed form and no
    optimizer run (e.g. DifferentialEvolution) is needed to locate a good
    anchor for the ``y`` reference block."""
    prec_like = np.linalg.inv(_LIKE_COV)
    prec_prior = np.eye(2) / _PRIOR_STD**2
    prec_gal = np.diag([1.0 / _GAL_STD**2, 0.0])
    cov_post = np.linalg.inv(prec_like + prec_prior + prec_gal)
    mean_post = cov_post @ (
        prec_like @ _LIKE_MEAN + np.array([_GAL_MEAN / _GAL_STD**2, 0.0])
    )
    return mean_post, cov_post


_Y_MODE, _COV_POST = _analytic_posterior()
# Tiny (not zero -- StudentTMixture requires cover_weight in (0, 1)) cover
# weight: the mandatory support-insurance cover component would otherwise
# swamp a *raw* Var[h] measurement quadratically (see the docstring of
# tests/test_laps_hybrid_ds.py::test_var_h_block_decomposition_fitted_vs_bad_ds_block,
# which uses the same 1e-6 convention for the same reason).
_TINY_COVER = 1.0e-6


def _y_block():
    """A y-block matched to the true posterior width (via the closed-form
    ``_COV_POST`` above), so that y itself contributes negligible bridge
    variance and the z (DS) block's quality is what dominates the
    diagnostics below."""
    return StudentTMixture(
        _Y_MODE,
        scales=(1.0,),
        df=5.0,
        base_scale=np.sqrt(np.diag(_COV_POST)),
        cover_weight=_TINY_COVER,
    )


def _toy_reference(ds_block):
    return ProductReference([([0, 1], _y_block()), ([2], ds_block)], names=["y", "z"])


def _fitted_ds_block(rng_seed=5, n_draws=2000):
    """Plan 2.4 MVP: fit the DS block to draws from the conditional prior at
    the anchor -- a well-matched z block."""
    rng = np.random.default_rng(rng_seed)
    draws = rng.normal(_DS_A + _DS_B * _Y_MODE[0], _DS_S, size=n_draws)
    return StudentTMixture.from_samples(
        draws[:, None], df=5.0, scales=(1.0,), cover_weight=_TINY_COVER
    )


def _bad_ds_block():
    """Deliberately mismatched z block: offset by 10*S and 10x too wide."""
    center = _DS_A + _DS_B * _Y_MODE[0] + 10.0 * _DS_S
    return StudentTMixture(
        np.array([center]),
        scales=(1.0,),
        df=5.0,
        base_scale=np.array([10.0 * _DS_S]),
        cover_weight=_TINY_COVER,
    )


@pytest.fixture(scope="module")
def toy_model():
    return _build_toy_model()


def test_bridge_block_diagnostics_schema_and_basic_sanity(toy_model):
    reference = _toy_reference(_fitted_ds_block())
    result = bridge_block_diagnostics(toy_model, reference, n=1024, rng=7)

    assert result["n"] == 1024
    assert result["block_names"] == ["y", "z"]
    assert 0.0 <= result["n_rejected"] <= 1024

    h = result["h"]
    assert 0.0 <= h["finite_fraction"] <= 1.0
    assert np.isfinite(h["var"])
    assert h["ess"] >= 0.0
    assert 0.0 <= h["ess_fraction"] <= 1.0
    assert np.isfinite(h["pareto_k_hat"])

    assert set(result["block_variance"].keys()) == {"y", "z"}
    for value in result["block_variance"].values():
        assert np.isfinite(value)

    cov = result["cov_matrix"]
    assert cov["labels"] == ["h", "y", "z"]
    matrix = np.asarray(cov["matrix"])
    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-10)  # symmetric

    assert set(result["leave_one_block_out_ess"].keys()) == {"y", "z"}
    assert set(result["leave_one_block_out_ess_fraction"].keys()) == {"y", "z"}
    assert set(result["block_tail_pareto_k_hat"].keys()) == {"y", "z"}
    for value in result["leave_one_block_out_ess"].values():
        assert value >= 0.0
    for value in result["block_tail_pareto_k_hat"].values():
        assert np.isfinite(value)

    assert result["block_swap"] == {}


def test_bridge_block_diagnostics_block_swap_attributes_damage_to_z(toy_model):
    """Task C: fitted z block vs a deliberately bad z block via `alternatives`.

    ``alternatives`` is the "virtual ESS with one block ideally corrected"
    diagnostic (guardrails 6.2): the block-swap Var[h] delta should attribute
    the damage to the z block regardless of which direction the swap runs
    (verified robust across 8 seeds during development; ESS/pareto_k_hat
    under a block-swap are *not* used here -- they can move non-monotonically
    with Var[h] when the swapped-in alternative has poor draw overlap with
    the sampling density, exactly the overlap caveat documented on
    ``bridge_block_diagnostics``):

    - starting from the *fitted* reference and swapping in the *bad* block
      as the alternative should raise Var[h] (the bad block would make
      things worse);
    - starting from the *bad* reference and swapping in the *fitted* block
      as the alternative should lower Var[h] (the fitted block is the
      correction that helps) -- this is the literal "one block ideally
      corrected" reading.
    """
    fitted_block = _fitted_ds_block()
    bad_block = _bad_ds_block()

    worse = bridge_block_diagnostics(
        toy_model, _toy_reference(fitted_block), n=2048, rng=11, alternatives={"z": bad_block}
    )
    assert "y" not in worse["block_swap"]
    assert worse["block_swap"]["z"]["var_delta"] > 0.0

    better = bridge_block_diagnostics(
        toy_model, _toy_reference(bad_block), n=2048, rng=11, alternatives={"z": fitted_block}
    )
    assert "y" not in better["block_swap"]
    assert better["block_swap"]["z"]["var_delta"] < 0.0


def test_bridge_block_diagnostics_leave_one_out_flags_the_bad_block(toy_model):
    """Within a single reference built with the deliberately bad z block,
    leave-one-block-out ESS should be higher for z (the bad block) than for
    y (the well-matched block): removing z's reference factor recovers more
    ESS than removing y's does, since z's correction is actively fighting
    the target -- the guardrails-6.2 "block whose removal raises ESS is
    actively hurting" signal (verified robust across 8 seeds during
    development). Only the ordering is asserted, not exact values, per the
    task's guidance.
    """
    result = bridge_block_diagnostics(
        toy_model, _toy_reference(_bad_ds_block()), n=2048, rng=21
    )
    loo = result["leave_one_block_out_ess_fraction"]
    assert np.isfinite(loo["y"]) and np.isfinite(loo["z"])
    assert loo["z"] > loo["y"]

    # And a well-fit z block should not exhibit this "removal helps" signal
    # relative to its own tail heuristic: with the fitted block, z's tail
    # diagnostic is better (lower) than y's -- the block-tail heuristic
    # correctly does *not* flag z as the worse block when z is well fit.
    good_result = bridge_block_diagnostics(
        toy_model, _toy_reference(_fitted_ds_block()), n=2048, rng=21
    )
    tail = good_result["block_tail_pareto_k_hat"]
    assert np.isfinite(tail["y"]) and np.isfinite(tail["z"])
    assert tail["z"] < tail["y"]


# ---------------------------------------------------------------------------
# Degenerate: all draws rejected by the model.
# ---------------------------------------------------------------------------


def test_bridge_block_diagnostics_all_rejected_no_crash():
    model = moasarc.Model()
    model.param("x", moasarc.Normal(0.0, 1.0))

    @model.guard
    def impossible(x):
        return False

    @model.likelihood
    def flat(x):
        return 0.0

    reference = ProductReference([([0], StudentTMixture(np.array([0.0]), scales=(1.0,), df=5.0))])

    result = bridge_block_diagnostics(model, reference, n=256, rng=3)

    assert result["n_rejected"] == 256
    assert result["h"]["finite_fraction"] == 0.0
    assert result["h"]["ess"] == 0.0
    assert result["h"]["ess_fraction"] == 0.0
    assert result["h"]["pareto_k_hat"] == 0.0
    assert np.isnan(result["h"]["var"])
    for value in result["leave_one_block_out_ess"].values():
        assert value == 0.0
    for value in result["block_tail_pareto_k_hat"].values():
        assert value == 0.0
