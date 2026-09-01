import math

import pytest

import moasarc


def test_flat_prior_is_unbounded_and_rejects_nonfinite_values():
    prior = moasarc.Flat()
    assert prior.bounds() == (-math.inf, math.inf)
    assert prior.log_prob(-1.0e100) == 0.0
    assert prior.log_prob(math.inf) == -math.inf


def test_log_flat_cancels_log_transform_without_finite_support():
    model = moasarc.Model()
    model.param("rho", moasarc.LogFlat())
    assert model.optimizer_bounds == [(-math.inf, math.inf)]
    assert model.log_prob([math.log(1.0e-30)]) == pytest.approx(0.0)
