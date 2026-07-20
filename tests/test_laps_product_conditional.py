"""P4-2 groundwork: ``ProductConditional``, the N-way conditional-block
composition primitive needed to nest ``q_Gal(g|y) * q_Kep(z)`` as the single
``conditional`` argument of an outer ``StructuredReference`` (giving the
full three-factor ``q0 = q_LC(y) * q_Gal(g|y) * q_Kep(h,k,c_i,lambda)`` from
``.note/PSK-LAPS_implementation_plan.md`` section 6.1).

Mirrors ``moasarc.laps.reference.ProductReference``'s partition/validation
contract but for conditional blocks (``sample_conditioned(y, rng)`` /
``log_prob_conditioned(z, y)`` instead of ``sample``/``log_prob``), and
additionally checks that every sub-block receives the *same* outer ``y``
(guardrails 3.2) -- including sub-blocks, like ``KeplerPriorBlock``, that
ignore ``y`` entirely.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from moasarc.laps.kepler_prior import KeplerPriorBlock
from moasarc.laps.reference import StudentTMixture
from moasarc.laps.structured import (
    BlockLayout,
    FixedAnchorConditional,
    ProductConditional,
    StructuredReference,
)


def _fixed_anchor_1d(loc=0.0, scale=1.0):
    density = StudentTMixture.from_samples(
        np.random.default_rng(0).normal(loc=loc, scale=scale, size=(2048, 1)), df=8.0,
    )
    return FixedAnchorConditional(density)


def test_rejects_empty_or_mismatched_blocks():
    with pytest.raises(ValueError):
        ProductConditional([])

    kepler = KeplerPriorBlock(e_max=0.95)
    with pytest.raises(ValueError):
        # wrong index count for a dim=4 block
        ProductConditional([([0, 1, 2], kepler)])


def test_rejects_gaps_and_overlaps():
    g = _fixed_anchor_1d()
    kepler = KeplerPriorBlock(e_max=0.95)
    with pytest.raises(ValueError):
        ProductConditional([([0], g), ([0, 2, 3, 4], kepler)])  # overlap at 0, gap at 1
    with pytest.raises(ValueError):
        ProductConditional([([0], g), ([2, 3, 4, 5], kepler)])  # gap at 1


def test_rejects_duplicate_names():
    g = _fixed_anchor_1d()
    kepler = KeplerPriorBlock(e_max=0.95)
    with pytest.raises(ValueError):
        ProductConditional(
            [([0], g), ([1, 2, 3, 4], kepler)], names=["same", "same"]
        )


def test_log_prob_conditioned_sums_the_sub_blocks_exactly():
    g = _fixed_anchor_1d(loc=2.0, scale=0.5)
    kepler = KeplerPriorBlock(e_max=0.95)
    composite = ProductConditional(
        [([0], g), ([1, 2, 3, 4], kepler)], names=["gal", "kep"]
    )
    assert composite.dim == 5

    y = np.zeros((3, 2))  # arbitrary outer y; both sub-blocks here ignore it
    z = np.array([
        [2.0, 0.0, 0.0, 0.0, 0.0],
        [1.7, 0.1, -0.2, 0.3, 1.0],
        [2.3, -0.1, 0.1, -0.5, -1.0],
    ])
    log_p = composite.log_prob_conditioned(z, y)
    blocks = composite.log_prob_blocks(z, y)
    assert set(blocks) == {"gal", "kep"}
    np.testing.assert_allclose(blocks["gal"] + blocks["kep"], log_p)

    expected_gal = g.log_prob_conditioned(z[:, [0]], y)
    expected_kep = kepler.log_prob_conditioned(z[:, 1:], y)
    np.testing.assert_allclose(blocks["gal"], expected_gal)
    np.testing.assert_allclose(blocks["kep"], expected_kep)
    assert np.all(np.isfinite(log_p))


def test_sample_conditioned_matches_the_sub_blocks_dimension():
    g = _fixed_anchor_1d()
    kepler = KeplerPriorBlock(e_max=0.95)
    composite = ProductConditional([([0], g), ([1, 2, 3, 4], kepler)])
    y = np.zeros((500, 1))
    z = composite.sample_conditioned(y, rng=np.random.default_rng(1))
    assert z.shape == (500, 5)

    log_p = composite.log_prob_conditioned(z, y)
    assert np.all(np.isfinite(log_p))
    # The kepler sub-block's eccentricity must respect its own support.
    h, k = z[:, 1], z[:, 2]
    assert np.all(h * h + k * k <= 0.95)


def test_ignores_y_entirely_when_every_sub_block_does():
    g = _fixed_anchor_1d()
    kepler = KeplerPriorBlock(e_max=0.95)
    composite = ProductConditional([([0], g), ([1, 2, 3, 4], kepler)])
    y_a = np.zeros((16, 3))
    y_b = np.full((16, 3), 99.0)
    z_a = composite.sample_conditioned(y_a, rng=np.random.default_rng(7))
    z_b = composite.sample_conditioned(y_b, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(z_a, z_b)

    log_p_a = composite.log_prob_conditioned(z_a, y_a)
    log_p_b = composite.log_prob_conditioned(z_a, y_b)
    np.testing.assert_array_equal(log_p_a, log_p_b)


def test_dim_y_agreement_is_enforced():
    class _DeclaresDimY:
        dim = 1
        dim_y = 2

        def sample_conditioned(self, y, rng=None):
            return np.zeros((np.atleast_2d(y).shape[0], 1))

        def log_prob_conditioned(self, z, y):
            return np.zeros(np.atleast_2d(z).shape[0])

    class _DeclaresDifferentDimY(_DeclaresDimY):
        dim_y = 3

    composite = ProductConditional([([0], _DeclaresDimY())])
    assert composite.dim_y == 2

    with pytest.raises(ValueError):
        ProductConditional([([0], _DeclaresDimY()), ([1], _DeclaresDifferentDimY())])


def test_nests_inside_structured_reference_as_the_full_conditional():
    # The exact composition this primitive exists for: an outer
    # StructuredReference's "conditional" argument is itself a
    # ProductConditional, giving q0(u) = q_LC(y) * q_Gal(g|y) * q_Kep(z).
    lc_reference = StudentTMixture.from_samples(
        np.random.default_rng(3).normal(size=(1024, 2)), df=5.0,
    )
    g = _fixed_anchor_1d(loc=-1.0, scale=0.3)
    kepler = KeplerPriorBlock(e_max=0.95)
    inner = ProductConditional([([0], g), ([1, 2, 3, 4], kepler)], names=["gal", "kep"])

    layout = BlockLayout(y_indices=[0, 1], z_indices=[2, 3, 4, 5, 6])
    q0 = StructuredReference(layout, lc_reference, inner)

    u = q0.sample(2000, rng=np.random.default_rng(4))
    assert u.shape == (2000, 7)
    log_p = q0.log_prob(u)
    assert np.all(np.isfinite(log_p))

    top_blocks = q0.log_prob_blocks(u)
    y, z = layout.split(u)
    inner_blocks = inner.log_prob_blocks(z, y)
    total = top_blocks["lc"] + inner_blocks["gal"] + inner_blocks["kep"]
    np.testing.assert_allclose(total, log_p)
