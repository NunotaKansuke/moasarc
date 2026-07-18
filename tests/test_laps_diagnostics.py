import numpy as np
import pytest
from scipy.stats import pareto

from moasarc.laps.diagnostics import pareto_k_hat, psis_diagnostic


def test_near_uniform_weights_are_good():
    log_weights = np.random.default_rng(0).normal(scale=0.01, size=2000)
    result = psis_diagnostic(log_weights)
    assert result["k_hat"] < 0.5
    assert result["status"] == "good"


def test_heavy_tailed_weights_are_flagged():
    # log-weights whose exponentials are Pareto(b=1) distributed have a GPD
    # tail with shape parameter ~ 1/b == 1, i.e. clearly in "bad" territory.
    rng = np.random.default_rng(1)
    weights = pareto.rvs(b=1.0, size=2000, random_state=rng)
    log_weights = np.log(weights)
    result = psis_diagnostic(log_weights)
    assert result["k_hat"] >= 0.7
    assert result["status"] == "bad"


def test_dominant_outliers_are_flagged():
    # A handful of particles carrying almost all the weight mass -- the
    # concrete "few particles dominate the importance weights" scenario the
    # diagnostic exists to catch.
    rng = np.random.default_rng(2)
    log_weights = rng.normal(scale=0.1, size=2000)
    log_weights[:5] = rng.normal(loc=40.0, scale=5.0, size=5)
    result = psis_diagnostic(log_weights)
    assert result["k_hat"] >= 0.5
    assert result["status"] in ("warn", "bad")


def test_all_minus_inf_does_not_crash():
    log_weights = np.full(200, -np.inf)
    result = psis_diagnostic(log_weights)
    assert result["k_hat"] == 0.0
    assert result["status"] == "good"


def test_all_equal_weights_does_not_crash():
    # h_i all identical (e.g. q_k already equals gamma_star up to a
    # constant): no tail, so no importance-sampling pathology to report.
    log_weights = np.full(500, 3.7)
    result = psis_diagnostic(log_weights)
    assert result["k_hat"] == 0.0
    assert result["status"] == "good"


def test_empty_input_does_not_crash():
    result = psis_diagnostic(np.array([]))
    assert result["k_hat"] == 0.0
    assert result["status"] == "good"


def test_tiny_n_does_not_crash():
    # Fewer points than the requested tail_fraction would give; the tail
    # widening logic must fall back gracefully instead of raising.
    for n in (1, 2, 3, 5):
        log_weights = np.random.default_rng(n).normal(size=n)
        result = psis_diagnostic(log_weights)
        assert np.isfinite(result["k_hat"])
        assert result["status"] in ("good", "warn", "bad")


def test_rejects_non_1d_input():
    with pytest.raises(ValueError):
        pareto_k_hat(np.zeros((10, 2)))


def test_status_thresholds_are_consistent_with_k_hat():
    # Cross-check the dict wrapper's classification directly against the
    # documented 0.5 / 0.7 thresholds, independent of any specific scenario.
    rng = np.random.default_rng(3)
    for _ in range(20):
        log_weights = rng.standard_t(df=rng.uniform(0.5, 20.0), size=500)
        result = psis_diagnostic(log_weights)
        k_hat = result["k_hat"]
        if k_hat >= 0.7:
            assert result["status"] == "bad"
        elif k_hat >= 0.5:
            assert result["status"] == "warn"
        else:
            assert result["status"] == "good"
