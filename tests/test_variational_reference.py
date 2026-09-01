import numpy as np

from moasarc.variational_reference import (
    GaussianConditionalReference,
    GaussianMixtureJointReference,
    TemperedVariationalMixtureReference,
    VariationalReference,
)


def _latent_samples():
    rng = np.random.default_rng(4)
    mean = np.array([11662.0, np.log(26.3), 0.032, np.log(0.0025), np.log(1e-3), np.log(0.92), 0.0, 0.04, -0.05])
    return mean + rng.normal(scale=1e-4, size=(128, 9))


def test_variational_reference_samples_have_finite_normalized_density(tmp_path):
    reference = VariationalReference.fit(_latent_samples(), tail_fraction=0.1, tail_scale=10.0)
    samples_a = reference.sample(256, np.random.default_rng(9))
    samples_b = reference.sample(256, np.random.default_rng(9))
    assert np.allclose(samples_a, samples_b)
    assert np.isfinite(reference.log_prob(samples_a)).all()
    assert np.isneginf(reference.log_prob(np.array([11662.0, -1.0, 0.03, 0.002, 0.001, 0.9, 0.0, 0.0, 0.0])))
    path = tmp_path / "q_y.npz"
    reference.save(path)
    restored = VariationalReference.load(path)
    assert np.allclose(reference.log_prob(samples_a), restored.log_prob(samples_a))


def test_optimizer_wrapper_has_the_q_s_log_jacobian():
    reference = VariationalReference.fit(_latent_samples())
    optimizer_reference = reference.optimizer_space()
    optimizer_samples = optimizer_reference.sample(32, np.random.default_rng(3))
    physical = optimizer_samples.copy()
    physical[:, (4, 5)] = np.exp(physical[:, (4, 5)])
    assert np.allclose(
        optimizer_reference.log_prob(optimizer_samples),
        reference.log_prob(physical) + optimizer_samples[:, 4] + optimizer_samples[:, 5],
    )


def test_tempered_mixture_reference_is_reproducible_and_round_trips(tmp_path):
    narrow = VariationalReference.fit(_latent_samples(), tail_fraction=0.02, tail_scale=3.0)
    wide = VariationalReference.fit(_latent_samples() + 0.01, tail_fraction=0.1, tail_scale=10.0)
    reference = TemperedVariationalMixtureReference((narrow, wide), (0.7, 0.3))
    first = reference.sample(100, np.random.default_rng(21))
    second = reference.sample(100, np.random.default_rng(21))
    assert np.allclose(first, second)
    assert np.isfinite(reference.log_prob(first)).all()
    path = tmp_path / "tempered_q_y.npz"
    reference.save(path)
    assert np.allclose(reference.log_prob(first), TemperedVariationalMixtureReference.load(path).log_prob(first))


def test_gaussian_conditional_matches_a_linear_joint_draw():
    rng = np.random.default_rng(8)
    y = rng.normal(size=(2000, 2))
    z = np.c_[1.0 + 2.0 * y[:, 0] - 0.5 * y[:, 1], -1.0 + 0.3 * y[:, 1]] + rng.normal(scale=0.1, size=(2000, 2))
    conditional = GaussianConditionalReference.fit(np.c_[y, z], dim_y=2)
    point = np.array([[0.3, -0.2]])
    draws = conditional.sample_conditioned(np.repeat(point, 10000, axis=0), np.random.default_rng(6))
    assert np.allclose(draws.mean(axis=0), [1.7, -1.06], atol=0.03)
    assert np.isfinite(conditional.log_prob_conditioned(draws[:10], np.repeat(point, 10, axis=0))).all()


def test_gaussian_mixture_joint_has_consistent_marginal_and_conditional():
    rng = np.random.default_rng(2)
    samples = np.r_[rng.normal(loc=-1.0, scale=0.2, size=(200, 3)), rng.normal(loc=1.0, scale=0.2, size=(200, 3))]
    joint = GaussianMixtureJointReference.fit(samples, dim_y=2, components=16, bandwidth=0.4, seed=3)
    y = joint.marginal.sample(64, np.random.default_rng(4))
    z = joint.conditional.sample_conditioned(y, np.random.default_rng(5))
    assert np.isfinite(joint.marginal.log_prob(y)).all()
    assert np.isfinite(joint.conditional.log_prob_conditioned(z, y)).all()
    assert np.isfinite(joint.log_prob(np.c_[y, z])).all()


def test_gaussian_mixture_joint_round_trips(tmp_path):
    rng = np.random.default_rng(17)
    joint = GaussianMixtureJointReference.fit(rng.normal(size=(300, 4)), dim_y=2, components=12, seed=18)
    rows = joint.sample(50, np.random.default_rng(19))
    path = tmp_path / "joint_q0.npz"
    joint.save(path)
    restored = GaussianMixtureJointReference.load(path)
    assert np.allclose(joint.log_prob(rows), restored.log_prob(rows))
