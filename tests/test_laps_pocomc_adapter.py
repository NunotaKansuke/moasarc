import numpy as np
import pytest

import moasarc
from moasarc.laps import ReferencePrior, StudentTMixture, build_bridge_factor, run_laps_smc

from _pocomc_seed import seed_everything

pytest.importorskip("pocomc")

# Likelihood term: correlated Gaussian in physical (== u, Identity transforms)
# space.  Together with the independent Normal priors the posterior is a known
# Gaussian: precision_post = prec_like + prec_prior, computed analytically in
# _analytic_posterior below.
_LIKE_MEAN = np.array([1.0, -0.5])
_LIKE_COV = np.array([[1.0, 0.8], [0.8, 2.0]])
_PRIOR_STD = 3.0


def _build_model():
    model = moasarc.Model()
    model.param("x", moasarc.Normal(0.0, _PRIOR_STD))
    model.param("y", moasarc.Normal(0.0, _PRIOR_STD))

    @model.guard
    def box(x, y):
        # Rejects a region carrying negligible posterior mass (> 10 sigma out)
        # so the analytic moments are unaffected, while giving the tests a
        # concrete guard-rejected region to probe.
        return abs(x) < 20.0 and abs(y) < 20.0

    precision = np.linalg.inv(_LIKE_COV)

    @model.likelihood
    def correlated_gaussian(x, y):
        delta = np.array([x, y]) - _LIKE_MEAN
        return -0.5 * float(delta @ precision @ delta)

    return model


def _build_engine_model():
    """Same target as _build_model(), but through Model.add_engine()."""

    class Engine:
        def log_likelihood(self, values):
            delta = np.array([values["x"], values["y"]]) - _LIKE_MEAN
            return -0.5 * float(delta @ np.linalg.inv(_LIKE_COV) @ delta)

    model = moasarc.Model()
    model.param("x", moasarc.Normal(0.0, _PRIOR_STD))
    model.param("y", moasarc.Normal(0.0, _PRIOR_STD))
    model.add_engine(Engine())
    return model


def _build_colliding_label_model():
    """A prior and likelihood deliberately sharing the display label ``prior``."""

    class prior:
        def log_likelihood(self, values):
            return -0.5 * values["x"] ** 2

    model = moasarc.Model()
    model.param("x", moasarc.Normal(0.0, 1.0))

    @model.prior
    def extra_prior(**_):
        return -1.0

    model.add_engine(prior())
    return model


def _analytic_posterior():
    prec_like = np.linalg.inv(_LIKE_COV)
    prec_prior = np.eye(2) / _PRIOR_STD**2
    cov_post = np.linalg.inv(prec_like + prec_prior)
    mean_post = cov_post @ (prec_like @ _LIKE_MEAN)
    return mean_post, cov_post


def _fit_reference(model):
    result = moasarc.optimize.DifferentialEvolution(
        population_size=32, max_iterations=200, seed=1
    ).maximize(model)
    center = np.asarray(result.position, dtype=float)
    return StudentTMixture(center, scales=(1.0, 3.0), df=5.0)


def test_reference_prior_exposes_pocomc_protocol():
    model = _build_model()
    reference = _fit_reference(model)
    prior = ReferencePrior(reference)

    assert prior.dim == model.n_params() == 2
    assert prior.bounds.shape == (2, 2)
    assert np.all(np.isinf(prior.bounds))

    draws = prior.rvs(64)
    assert draws.shape == (64, 2)
    log_pdf = prior.logpdf(draws)
    assert log_pdf.shape == (64,)
    assert np.allclose(log_pdf, reference.log_prob(draws))


def test_bridge_factor_matches_log_density_difference():
    model = _build_model()
    reference = _fit_reference(model)
    bridge = build_bridge_factor(model, reference)

    rng = np.random.default_rng(7)
    batch = reference.center + rng.normal(scale=1.5, size=(16, 2))

    expected = np.asarray(model.log_prob_batch(batch)) - reference.log_prob(batch)
    assert np.allclose(bridge(batch), expected, rtol=0.0, atol=1.0e-12)

    for point in batch[:4]:
        single = bridge(point)
        assert isinstance(single, float)
        assert single == pytest.approx(
            model.log_prob(point) - float(np.reshape(reference.log_prob(point), -1)[0]),
            abs=1.0e-12,
        )


def test_bridge_factor_maps_guard_rejection_to_neg_inf_not_nan():
    model = _build_model()
    reference = _fit_reference(model)
    bridge = build_bridge_factor(model, reference)

    rejected = np.array([30.0, 0.0])  # outside the guard box
    assert model.log_prob(rejected) == -np.inf
    single = bridge(rejected)
    assert single == -np.inf
    assert not np.isnan(single)

    mixed = np.vstack([rejected, reference.center])
    out = bridge(mixed)
    assert out.shape == (2,)
    assert out[0] == -np.inf
    assert np.isfinite(out[1])
    assert not np.any(np.isnan(out))


def test_run_laps_smc_recovers_analytic_gaussian_posterior():
    model = _build_model()
    reference = _fit_reference(model)

    seed_everything(42)
    result = run_laps_smc(
        model,
        reference,
        n_total=1024,
        n_evidence=0,
        progress=False,
        n_effective=256,
        n_active=128,
        precondition=False,
        random_state=42,
    )

    samples = result["samples"]
    weights = result["weights"]
    assert samples.ndim == 2 and samples.shape[1] == 2
    assert weights.shape == (len(samples),)
    assert np.all(weights >= 0.0)
    assert weights.sum() == pytest.approx(1.0, abs=1.0e-8)

    mean_post, cov_post = _analytic_posterior()
    sample_mean = weights @ samples
    centered = samples - sample_mean
    sample_cov = (weights[:, None] * centered).T @ centered

    assert sample_mean == pytest.approx(mean_post, abs=0.25)
    assert sample_cov == pytest.approx(cov_post, abs=0.4)

    # Plan 4.2 decomposition: recomputed pieces must reassemble the target,
    # and log_target must equal a direct Model.log_prob recomputation.
    assert np.allclose(
        result["log_target"],
        result["log_likelihood"] + result["log_scientific_prior"],
    )
    direct = np.array([model.log_prob(theta) for theta in samples[:8]])
    assert np.allclose(result["log_target"][:8], direct)
    assert np.allclose(result["log_reference"], reference.log_prob(samples))
    assert "likelihood" in result["log_prob_components"]
    assert "prior_and_jacobian" in result["log_prob_components"]
    assert np.all(np.isfinite(result["log_target"]))


def test_run_laps_smc_classifies_engine_terms_as_likelihood():
    model = _build_engine_model()
    reference = _fit_reference(model)
    seed_everything(7)
    result = run_laps_smc(
        model,
        reference,
        n_total=512,
        n_evidence=0,
        progress=False,
        n_effective=128,
        n_active=64,
        precondition=False,
        random_state=7,
    )

    assert "Engine" in result["log_prob_components"]
    assert np.allclose(
        result["log_likelihood"], result["log_prob_components"]["Engine"]
    )
    assert np.allclose(
        result["log_target"], result["log_likelihood"] + result["log_scientific_prior"]
    )


def test_run_laps_smc_separates_kinds_when_labels_collide():
    model = _build_colliding_label_model()
    reference = _fit_reference(model)
    seed_everything(8)
    result = run_laps_smc(
        model,
        reference,
        n_total=512,
        n_evidence=0,
        progress=False,
        n_effective=128,
        n_active=64,
        precondition=False,
        random_state=8,
    )

    # The label-level view necessarily aggregates both terms, but the
    # likelihood output must contain only the engine's contribution.
    assert "prior" in result["log_prob_components"]
    expected = -0.5 * result["samples"][:, 0] ** 2
    assert np.allclose(result["log_likelihood"], expected)
    assert np.allclose(
        result["log_target"], result["log_likelihood"] + result["log_scientific_prior"]
    )
