import numpy as np

from moasarc.laps import ShellFlowConfig, ShellFlowReference, build_lightcurve_reference


def _gaussian_chi2(rows):
    rows = np.asarray(rows, dtype=float)
    one = rows.ndim == 1
    rows = np.atleast_2d(rows)
    value = np.sum(rows * rows / np.array([1.0, 4.0]), axis=1)
    return float(value[0]) if one else value


def _banana_chi2(rows):
    rows = np.asarray(rows, dtype=float)
    one = rows.ndim == 1
    rows = np.atleast_2d(rows)
    x, y = rows[:, 0], rows[:, 1]
    value = (x / 1.5) ** 2 + ((y - 0.35 * (x * x - 1.0)) / 0.45) ** 2
    return float(value[0]) if one else value


def _config(seed):
    return ShellFlowConfig(seed=seed, max_shells=4, proposals_per_shell=900,
                           min_shell_points=30, tail_fraction=0.08)


def test_best_fit_only_is_reproducible_and_has_finite_density(tmp_path):
    first = build_lightcurve_reference(_gaussian_chi2, [0.0, 0.0], config=_config(5))
    second = build_lightcurve_reference(_gaussian_chi2, [0.0, 0.0], config=_config(5))
    np.testing.assert_allclose(first.weights, second.weights)
    np.testing.assert_allclose(first.sample(25, np.random.default_rng(1)), second.sample(25, np.random.default_rng(1)))
    draws = first.sample(300, np.random.default_rng(7))
    assert np.isfinite(first.log_prob(draws)).all()
    assert len(first.diagnostics) >= 2
    assert any(item.accepted > 0 for item in first.diagnostics[1:])
    first.save(tmp_path / "reference.npz")
    loaded = ShellFlowReference.load(tmp_path / "reference.npz")
    np.testing.assert_allclose(loaded.log_prob(draws), first.log_prob(draws))


def test_banana_coverage_and_outer_tail_generation():
    first = build_lightcurve_reference(_banana_chi2, [0.0, -0.35], config=_config(9))
    other = build_lightcurve_reference(_banana_chi2, [0.0, -0.35], config=_config(10))
    draws = first.sample(3000, np.random.default_rng(11))
    # A shell reference should visit the curved, non-local arm rather than only y0.
    assert np.quantile(draws[:, 0], 0.95) > 1.0
    assert np.quantile(np.abs(draws[:, 0]), 0.95) > 1.2
    assert np.isfinite(first.log_prob(draws)).all()
    # Independent seeds retain comparable central scale (not exact samples).
    assert 0.4 < np.std(draws[:, 0]) / np.std(other.sample(3000, np.random.default_rng(12))[:, 0]) < 2.5
    tail_draws = first.tail.sample(100, np.random.default_rng(2))
    assert np.max(np.linalg.norm(tail_draws - first.center, axis=1)) > 2.0
