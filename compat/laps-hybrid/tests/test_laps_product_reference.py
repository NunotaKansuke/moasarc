import numpy as np
import pytest

from moasarc.laps import ProductReference, StudentTMixture
from moasarc.laps.pocomc_adapter import ReferencePrior


def _correlated_samples(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    mean = np.array([3.0, -2.0])
    cov = np.array([[4.0, 1.5], [1.5, 1.0]])
    return rng.multivariate_normal(mean, cov, size=n), mean, cov


# ---------------------------------------------------------------------------
# StudentTMixture.from_samples
# ---------------------------------------------------------------------------


def test_from_samples_recovers_mean_and_std():
    samples, mean, cov = _correlated_samples()
    ref = StudentTMixture.from_samples(samples, df=8.0, scales=(1.0, 3.0))

    assert ref.dim == 2
    # Uniform weights -> exact plain mean.
    assert ref.center == pytest.approx(samples.mean(axis=0), rel=1.0e-8)
    assert ref.center == pytest.approx(mean, abs=0.1)

    # The narrowest ("scales[0]") component's *effective* std (i.e. the
    # Student-t moment-matching correction undone) should reproduce the
    # weighted sample std, and be close to the true generating std.
    narrowest_scale = ref._diag_scales[0]
    effective_std = narrowest_scale * np.sqrt(ref.df / (ref.df - 2.0))
    assert effective_std == pytest.approx(samples.std(axis=0), rel=1.0e-6)
    assert effective_std == pytest.approx(np.sqrt(np.diag(cov)), rel=0.15)


def test_from_samples_cover_regression_far_points_finite():
    samples, mean, _ = _correlated_samples()
    ref = StudentTMixture.from_samples(samples)

    far = mean + 1.0e6
    log_prob_far = ref.log_prob(far.reshape(1, -1))
    assert np.isfinite(log_prob_far).all()

    rng = np.random.default_rng(11)
    far_points = mean + rng.uniform(-1.0e5, 1.0e5, size=(25, 2))
    log_probs = ref.log_prob(far_points)
    assert log_probs.shape == (25,)
    assert np.isfinite(log_probs).all()


def test_from_samples_handles_degenerate_dimension_without_zero_scale():
    rng = np.random.default_rng(2)
    samples = np.zeros((100, 2))
    samples[:, 0] = rng.normal(loc=1.0, scale=2.0, size=100)
    # samples[:, 1] is exactly constant -> degenerate dimension.
    ref = StudentTMixture.from_samples(samples)

    narrowest_scale = ref._diag_scales[0]
    assert narrowest_scale[1] > 0.0
    assert np.isfinite(narrowest_scale).all()


def test_from_samples_rejects_bad_inputs():
    samples, _, _ = _correlated_samples(n=100)

    with pytest.raises(ValueError):
        StudentTMixture.from_samples(samples[:, 0])  # 1-D, not (n, dim)
    with pytest.raises(ValueError):
        StudentTMixture.from_samples(samples[:1])  # only one row

    bad = samples.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        StudentTMixture.from_samples(bad)

    with pytest.raises(ValueError):
        StudentTMixture.from_samples(samples, sample_weights=np.zeros(samples.shape[0]))
    with pytest.raises(ValueError):
        StudentTMixture.from_samples(samples, sample_weights=-np.ones(samples.shape[0]))
    with pytest.raises(ValueError):
        StudentTMixture.from_samples(samples, sample_weights=np.ones(5))  # wrong length
    with pytest.raises(ValueError):
        StudentTMixture.from_samples(samples, scales=())


# ---------------------------------------------------------------------------
# ProductReference construction / validation
# ---------------------------------------------------------------------------


def test_product_reference_rejects_overlap_gap_and_wrong_dim():
    density_a = StudentTMixture(np.zeros(2))
    density_b = StudentTMixture(np.zeros(1))

    # Overlapping indices (1 appears in both blocks).
    with pytest.raises(ValueError):
        ProductReference([((0, 1), density_a), ((1, 2), density_b)])

    # Missing index (gap at 2; also leaves 3 out of range).
    with pytest.raises(ValueError):
        ProductReference([((0, 1), density_a), ((3,), density_b)])

    # Wrong block dim: 3 indices given to a 2-D density.
    with pytest.raises(ValueError):
        ProductReference([((0, 1, 2), density_a)])

    # Empty blocks sequence.
    with pytest.raises(ValueError):
        ProductReference([])


# ---------------------------------------------------------------------------
# log_prob additivity
# ---------------------------------------------------------------------------


def test_log_prob_additivity_across_blocks():
    density_a = StudentTMixture(np.array([1.0, -1.0]), scales=(1.0, 2.0), df=6.0)
    density_b = StudentTMixture(np.array([0.5]), scales=(1.0, 3.0), df=6.0)
    product = ProductReference([((0, 1), density_a), ((2,), density_b)])

    assert product.dim == 3

    rng = np.random.default_rng(3)
    u = rng.normal(size=(10, 3))
    expected = density_a.log_prob(u[:, [0, 1]]) + density_b.log_prob(u[:, [2]])
    actual = product.log_prob(u)
    np.testing.assert_allclose(actual, expected)


# ---------------------------------------------------------------------------
# Single block == underlying density
# ---------------------------------------------------------------------------


def test_single_block_equals_underlying_density():
    density = StudentTMixture(np.array([2.0, -3.0, 0.5]), scales=(1.0, 4.0), df=5.0)
    product = ProductReference([((0, 1, 2), density)])

    assert product.dim == 3

    rng = np.random.default_rng(4)
    u = rng.normal(size=(15, 3))
    np.testing.assert_allclose(product.log_prob(u), density.log_prob(u))

    rng2 = np.random.default_rng(5)
    draws = product.sample(1000, rng=rng2)
    assert draws.shape == (1000, 3)


# ---------------------------------------------------------------------------
# Non-contiguous / permuted index blocks
# ---------------------------------------------------------------------------


def test_noncontiguous_blocks_scatter_to_correct_columns():
    density_a = StudentTMixture(
        np.array([10.0, -10.0]), scales=(1.0,), df=8.0, cover_weight=0.02
    )
    density_b = StudentTMixture(np.array([0.0]), scales=(1.0,), df=8.0, cover_weight=0.02)
    # block A occupies columns (0, 2); block B occupies column (1,).
    product = ProductReference([((0, 2), density_a), ((1,), density_b)])
    assert product.dim == 3

    rng = np.random.default_rng(6)
    draws = product.sample(20_000, rng=rng)
    assert draws.shape == (20_000, 3)

    means = draws.mean(axis=0)
    assert means[0] == pytest.approx(10.0, abs=0.5)
    assert means[2] == pytest.approx(-10.0, abs=0.5)
    assert means[1] == pytest.approx(0.0, abs=0.5)


def test_nested_product_reference_duck_types_as_a_block():
    # A ProductReference can itself serve as a block density (plan 5.1).
    inner = ProductReference(
        [
            ((0,), StudentTMixture(np.array([1.0]))),
            ((1,), StudentTMixture(np.array([-1.0]))),
        ]
    )
    outer = ProductReference([((0, 1), inner), ((2,), StudentTMixture(np.array([5.0])))])

    assert outer.dim == 3
    rng = np.random.default_rng(7)
    draws = outer.sample(200, rng=rng)
    assert draws.shape == (200, 3)
    log_probs = outer.log_prob(draws)
    assert log_probs.shape == (200,)
    assert np.isfinite(log_probs).all()


# ---------------------------------------------------------------------------
# Duck-typing with pocomc_adapter.ReferencePrior
# ---------------------------------------------------------------------------


def test_reference_prior_duck_types_product_reference():
    density_a = StudentTMixture(np.array([1.0, 2.0]))
    density_b = StudentTMixture(np.array([-1.0]))
    product = ProductReference([((0, 1), density_a), ((2,), density_b)])

    prior = ReferencePrior(product)
    assert prior.dim == 3
    assert prior.bounds.shape == (3, 2)
    assert np.all(np.isneginf(prior.bounds[:, 0]))
    assert np.all(np.isposinf(prior.bounds[:, 1]))

    draws = prior.rvs(size=50)
    assert draws.shape == (50, 3)

    log_probs = prior.logpdf(draws)
    assert log_probs.shape == (50,)
    assert np.isfinite(log_probs).all()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_sample_is_deterministic_given_rng_seed():
    density_a = StudentTMixture(np.array([1.0, 2.0]))
    density_b = StudentTMixture(np.array([-1.0]))
    product = ProductReference([((0, 1), density_a), ((2,), density_b)])

    draws_1 = product.sample(100, rng=np.random.default_rng(42))
    draws_2 = product.sample(100, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(draws_1, draws_2)

    draws_3 = product.sample(100, rng=7)
    draws_4 = product.sample(100, rng=7)
    np.testing.assert_array_equal(draws_3, draws_4)
