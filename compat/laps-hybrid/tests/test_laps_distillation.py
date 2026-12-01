import numpy as np
import pytest

import moasarc
from moasarc.laps import StudentTMixture
from moasarc.laps.distillation import distill_step, run_distillation

from _pocomc_seed import seed_everything

# Likelihood: correlated Gaussian whose orientation (strong negative
# correlation) disagrees with the axis-aligned isotropic priors, so the
# posterior is deliberately a poor match for the isotropic initial
# StudentTMixture and distillation has something real to improve.
_LIKE_MEAN = np.array([1.2, -0.7])
_LIKE_COV = np.array([[1.0, -0.85], [-0.85, 1.0]])
_PRIOR_STD = 3.0


def _build_model():
    model = moasarc.Model()
    model.param("x", moasarc.Normal(0.0, _PRIOR_STD))
    model.param("y", moasarc.Normal(0.0, _PRIOR_STD))

    @model.guard
    def box(x, y):
        # Carries negligible posterior mass (>10 sigma out) so analytic
        # moments are unaffected, but gives the pilot loop a concrete
        # guard-rejected region: wide proposals and the cover component will
        # land draws here, exercising the -inf handling.
        return abs(x) < 20.0 and abs(y) < 20.0

    precision = np.linalg.inv(_LIKE_COV)

    @model.likelihood
    def correlated_gaussian(x, y):
        delta = np.array([x, y]) - _LIKE_MEAN
        return -0.5 * float(delta @ precision @ delta)

    return model


def _analytic_posterior():
    prec_like = np.linalg.inv(_LIKE_COV)
    prec_prior = np.eye(2) / _PRIOR_STD**2
    cov_post = np.linalg.inv(prec_like + prec_prior)
    mean_post = cov_post @ (prec_like @ _LIKE_MEAN)
    return mean_post, cov_post


def _initial_reference(model):
    result = moasarc.optimize.DifferentialEvolution(
        population_size=32, max_iterations=200, seed=1
    ).maximize(model)
    center = np.asarray(result.position, dtype=float)
    # Deliberately wide and isotropic (posterior sigma ~ 0.7): a poor initial
    # match that distillation should visibly improve.
    return StudentTMixture(center, scales=(1.0, 2.0), df=5.0, base_scale=4.0)


def _fresh_h(model, reference, n, seed):
    """h = log gamma_star - log q on a fresh batch; finite entries only."""
    rng = np.random.default_rng(seed)
    u = reference.sample(n, rng=rng)
    h = np.asarray(model.log_prob_batch(u), dtype=float) - reference.log_prob(u)
    return h[np.isfinite(h)]


def _lambda1(model, reference, n, rho, seed):
    from moasarc.laps.ess import bisect_for_target_ess

    rng = np.random.default_rng(seed)
    u = reference.sample(n, rng=rng)
    log_target = np.asarray(model.log_prob_batch(u), dtype=float)
    h = np.where(np.isfinite(log_target), log_target - reference.log_prob(u), -np.inf)
    return bisect_for_target_ess(h, rho * n)


def test_distill_step_basic_contract_and_h_variance_improvement():
    model = _build_model()
    reference = _initial_reference(model)

    new_reference, diag = distill_step(
        model, reference, n_pilot=768, rho_train=0.5, rng=np.random.default_rng(11)
    )

    assert isinstance(new_reference, StudentTMixture)
    assert np.isfinite(diag["eta"])
    assert 0.0 <= diag["eta"] <= 1.0
    assert diag["n_pilot"] == 768
    assert 0 <= diag["n_rejected"] < 768
    assert np.isfinite(diag["train_ess"]) and diag["train_ess"] > 0.0
    assert np.isfinite(diag["h_var"])

    # Cover safeguard must survive the refit: finite log_prob arbitrarily far
    # from the center (no support holes, plan 3.4/13).
    far = np.vstack(
        [new_reference.center + 1.0e5, new_reference.center - 3.0e4]
    )
    far_log_prob = new_reference.log_prob(far)
    assert np.all(np.isfinite(far_log_prob))

    # Key regression check: Var[h] on fresh batches (each under its own
    # proposal) must not get worse, and for this deliberately mismatched
    # start it should actually improve.  Loose factor guards against Monte
    # Carlo noise from the modest batch size.
    var_old = _fresh_h(model, reference, 768, seed=202).var()
    var_new = _fresh_h(model, new_reference, 768, seed=203).var()
    assert var_new < 1.2 * var_old
    assert var_new < var_old  # expected strict improvement with these seeds


def test_distill_step_zero_weight_for_rejected_draws():
    model = _build_model()
    reference = _initial_reference(model)

    # The cover component (default scale = base * 10 * max(scales) = 80) puts
    # ~5% of draws far outside the |u| < 20 guard box, so rejections occur.
    _, diag = distill_step(
        model, reference, n_pilot=1024, rho_train=0.5, rng=np.random.default_rng(3)
    )
    assert diag["n_rejected"] > 0
    # Rejected draws carried zero weight, never nan: every reported training
    # statistic stays finite.
    assert np.isfinite(diag["train_ess"])
    assert np.isfinite(diag["max_train_weight"])
    assert 0.0 < diag["max_train_weight"] <= 1.0


def test_distill_step_short_circuits_when_ess_target_already_met():
    # Prior-only target closely matched by the proposal: h has low variance,
    # so eta = 1 already satisfies a modest ESS target and bisection
    # short-circuits at the upper endpoint.
    model = moasarc.Model()
    model.param("x", moasarc.Normal(2.0, 1.0))
    model.param("y", moasarc.Normal(-1.0, 1.0))
    reference = StudentTMixture(np.array([2.0, -1.0]), scales=(1.0,), df=5.0)

    new_reference, diag = distill_step(
        model, reference, n_pilot=512, rho_train=0.05, rng=np.random.default_rng(9)
    )
    assert diag["eta"] == 1.0
    assert isinstance(new_reference, StudentTMixture)
    assert np.all(np.isfinite(new_reference.log_prob(np.array([[100.0, -100.0]]))))


def test_run_distillation_terminates_and_improves_lambda1():
    model = _build_model()
    initial = _initial_reference(model)

    final, history = run_distillation(
        model,
        initial,
        max_iterations=3,
        n_pilot=512,
        rho_train=0.5,
        held_out_fraction=0.25,
        seed=5,
    )

    assert isinstance(final, StudentTMixture)
    # history: initial validation entry + at most max_iterations step entries.
    assert 2 <= len(history) <= 4
    assert history[0]["iteration"] == 0
    assert history[-1]["stop_reason"] in {
        "lambda1_plateau",
        "degenerate_eta",
        "max_iterations",
    }
    assert 0 <= history[-1]["best_iteration"] <= len(history) - 1
    for entry in history:
        assert 0.0 <= entry["val_lambda1"] <= 1.0
    for entry in history[1:]:
        assert 0.0 <= entry["train_eta"] <= 1.0

    # Frozen reference keeps full support.
    assert np.all(np.isfinite(final.log_prob(np.array([[1.0e5, -1.0e5]]))))

    # The distilled reference should reach a strictly higher first production
    # temperature lambda_1 (plan 3.6 metric) than the deliberately poor
    # initial reference, measured on fresh batches.
    lam_initial = _lambda1(model, initial, 512, rho=0.5, seed=77)
    lam_final = _lambda1(model, final, 512, rho=0.5, seed=78)
    assert lam_final > lam_initial


def test_distilled_reference_recovers_analytic_posterior_via_pocomc():
    pytest.importorskip("pocomc")
    from moasarc.laps import run_laps_smc

    model = _build_model()
    initial = _initial_reference(model)
    final, _ = run_distillation(
        model,
        initial,
        max_iterations=2,
        n_pilot=384,
        rho_train=0.5,
        seed=13,
    )

    # End-to-end integration: production run draws *fresh* particles from the
    # frozen distilled reference (plan 2.4).  Correctness must hold regardless
    # of distillation quality since lambda = 1 recovers the exact target.
    seed_everything(42)
    result = run_laps_smc(
        model,
        final,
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
    assert weights.sum() == pytest.approx(1.0, abs=1.0e-8)

    mean_post, cov_post = _analytic_posterior()
    sample_mean = weights @ samples
    centered = samples - sample_mean
    sample_cov = (weights[:, None] * centered).T @ centered

    assert sample_mean == pytest.approx(mean_post, abs=0.25)
    assert sample_cov == pytest.approx(cov_post, abs=0.4)
    assert np.all(np.isfinite(result["log_target"]))
