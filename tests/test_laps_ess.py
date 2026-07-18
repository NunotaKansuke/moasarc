"""Tests for the LAPS-SMC importance-weight ESS bisection utilities."""

import numpy as np
import pytest

from moasarc.laps.ess import bisect_for_target_ess, importance_ess


class TestImportanceEss:
    def test_uniform_weights_give_ess_equal_to_n(self):
        assert importance_ess(np.zeros(50)) == pytest.approx(50.0)

    def test_stable_under_huge_and_tiny_unnormalized_offsets(self):
        # Naive exp() would overflow (5000) or underflow (-5000); the max
        # subtraction must keep the ESS exactly at N in both cases.
        assert importance_ess(np.full(64, 5000.0)) == pytest.approx(64.0)
        assert importance_ess(np.full(64, -5000.0)) == pytest.approx(64.0)

    def test_single_dominant_weight_gives_ess_near_one(self):
        log_weights = np.full(100, -1000.0)
        log_weights[0] = 0.0
        assert importance_ess(log_weights) == pytest.approx(1.0)

    def test_all_minus_inf_returns_zero_not_nan(self):
        result = importance_ess(np.full(10, -np.inf))
        assert result == 0.0
        assert not np.isnan(result)

    def test_minus_inf_entries_contribute_zero_weight(self):
        log_weights = np.array([0.0, 0.0, -np.inf, -np.inf])
        assert importance_ess(log_weights) == pytest.approx(2.0)

    def test_empty_input_returns_zero(self):
        assert importance_ess(np.array([])) == 0.0

    def test_rejects_non_1d_input(self):
        with pytest.raises(ValueError, match="1-D"):
            importance_ess(np.zeros((3, 3)))


class TestBisectForTargetEss:
    def setup_method(self):
        rng = np.random.default_rng(0)
        self.h = 3.0 * rng.normal(size=500)  # real spread: ESS(1*h) << 100
        self.n = self.h.size

    def test_found_t_achieves_target_and_sits_on_the_boundary(self):
        target = 100.0
        tol = 1.0e-6
        t = bisect_for_target_ess(self.h, target, tol=tol)
        assert 0.0 < t < 1.0
        # The returned point satisfies the constraint outright...
        assert importance_ess(t * self.h) >= target
        # ...and a point just past the tolerance band violates it, so this is
        # the boundary rather than an arbitrary feasible point.
        assert importance_ess((t + 2.0 * tol) * self.h) < target

    def test_full_step_reaching_target_returns_hi_directly(self):
        rng = np.random.default_rng(1)
        low_variance_h = 1.0e-3 * rng.normal(size=500)
        t = bisect_for_target_ess(low_variance_h, 400.0)
        assert t == 1.0

    def test_target_equal_to_n_returns_lo(self):
        t = bisect_for_target_ess(self.h, float(self.n), tol=1.0e-6)
        assert t == pytest.approx(0.0, abs=1.0e-6)
        # ESS at t=0 equals N by definition (all weights equal).

    def test_target_above_n_raises_value_error(self):
        with pytest.raises(ValueError, match="unreachable"):
            bisect_for_target_ess(self.h, float(self.n) + 1.0)

    def test_minus_inf_h_entries_are_handled(self):
        # Particles outside the target support (h = -inf) get zero weight for
        # any t > 0 while t = 0 keeps uniform weights by convention.
        h = np.concatenate([self.h, np.full(5, -np.inf)])
        target = 100.0
        t = bisect_for_target_ess(h, target)
        assert 0.0 < t < 1.0
        assert importance_ess(t * h) >= target

    def test_nan_in_h_raises(self):
        h = np.array([0.0, np.nan, 1.0])
        with pytest.raises(ValueError, match="nan"):
            bisect_for_target_ess(h, 2.0)

    def test_invalid_bracket_raises(self):
        with pytest.raises(ValueError, match="lo < hi"):
            bisect_for_target_ess(self.h, 10.0, lo=1.0, hi=0.5)
