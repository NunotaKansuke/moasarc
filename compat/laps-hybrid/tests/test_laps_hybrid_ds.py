"""V1 invariance test for the explicit-DS hybrid parameterization (H1-3).

Plan references (``.note/LAPS-SMC_hybrid_parameterization_plan.md``):

- section 2.1/2.2: product reference ``q0(y, z) = q_LC(y) * r(z|y)`` and the
  bridge cancellation -- when the likelihood does not touch ``z`` and ``r``
  matches the conditional scientific prior, the ``z`` direction drops out of
  the importance weight ``h`` entirely.
- section 8 V1: the explicit-z route and the analytically marginalized route
  must produce the same ``y``-marginal posterior within MC error.
- section 8 V3: with ``L`` independent of ``z``, the ``z`` posterior must be
  exactly the conditional prior ``p(z|y)``.

The toy is fully Gaussian so every one of those statements has a closed form:

- ``y = (y1, y2)`` carry independent ``Normal(0, 3)`` parameter priors and a
  correlated-Gaussian likelihood pinning them near ``_LIKE_MEAN``.
- ``z = DS`` carries a *wide uniform* parameter prior (constant density: it
  contributes only a normalization shift, which posterior comparisons never
  see) and its actual physical structure comes from a duck-typed "galactic"
  provider: ``p(y1, DS) = N(y1; GM, GS^2) * N(DS; A + B*y1, S^2)``.
- The likelihood never reads DS, so the marginalized oracle model just
  replaces the joint provider with the analytic integral
  ``log Int p(y1, DS) dDS = log N(y1; GM, GS^2)``.

The posterior over ``(y1, y2)`` is then the Gaussian computed by
``_analytic_posterior``, identical for both routes, and the DS posterior is
exactly ``N(A + B*y1, S^2)`` conditionally on ``y1``.
"""

import numpy as np
import pytest

import moasarc
from moasarc.laps import (
    ProductReference,
    StudentTMixture,
    build_bridge_factor,
    run_laps_smc,
)

from _pocomc_seed import seed_everything

pytest.importorskip("pocomc")

# Likelihood pinning y = (y1, y2): same correlated-Gaussian pattern as
# test_laps_pocomc_adapter.py.
_LIKE_MEAN = np.array([1.0, -0.5])
_LIKE_COV = np.array([[1.0, 0.8], [0.8, 2.0]])
_PRIOR_STD = 3.0

# Galactic joint p(y1, DS) = N(y1; GM, GS^2) * N(DS; A + B*y1, S^2).
_GAL_MEAN = 0.5
_GAL_STD = 1.5
_DS_A = 8.0
_DS_B = 0.6
_DS_S = 0.5

# Wide flat box for the DS *parameter* prior: carries only a constant
# -log(width), never shapes the posterior.
_DS_BOX = 100.0

_SMC_SETTINGS = dict(
    n_total=1024,
    n_evidence=0,
    progress=False,
    n_effective=256,
    n_active=128,
    precondition=False,
)


def _log_normal(value, mean, std):
    z = (np.asarray(value, dtype=float) - mean) / std
    return -0.5 * z * z - np.log(std) - 0.5 * np.log(2.0 * np.pi)


class _JointGalacticProvider:
    """Analytic stand-in for gapmoe's joint physical density p(y1, DS)."""

    names = ("y1", "DS")

    def log_density(self, theta, *, context=None, magnitudes=None):
        y1, ds = theta
        return float(
            _log_normal(y1, _GAL_MEAN, _GAL_STD)
            + _log_normal(ds, _DS_A + _DS_B * y1, _DS_S)
        )


class _MarginalGalacticProvider:
    """The analytically integrated oracle: log Int p(y1, DS) dDS."""

    names = ("y1",)

    def log_density(self, theta, *, context=None, magnitudes=None):
        (y1,) = theta
        return float(_log_normal(y1, _GAL_MEAN, _GAL_STD))


def _add_y_structure(model):
    model.param("y1", moasarc.Normal(0.0, _PRIOR_STD))
    model.param("y2", moasarc.Normal(0.0, _PRIOR_STD))
    precision = np.linalg.inv(_LIKE_COV)

    @model.likelihood
    def correlated_gaussian(y1, y2):
        delta = np.array([y1, y2]) - _LIKE_MEAN
        return -0.5 * float(delta @ precision @ delta)

    return model


def _build_explicit_model():
    """Explicit route: DS is a sampled parameter, joint galactic term."""
    model = moasarc.Model()
    _add_y_structure(model)
    model.param("DS", moasarc.Uniform(-_DS_BOX, _DS_BOX))
    model.galactic_prior(_JointGalacticProvider())
    return model


def _build_marginal_model():
    """Oracle route: DS integrated out analytically."""
    model = moasarc.Model()
    _add_y_structure(model)
    model.galactic_prior(_MarginalGalacticProvider())
    return model


def _analytic_posterior():
    """Closed-form Gaussian posterior over (y1, y2), shared by both routes."""
    prec_like = np.linalg.inv(_LIKE_COV)
    prec_prior = np.eye(2) / _PRIOR_STD**2
    prec_gal = np.diag([1.0 / _GAL_STD**2, 0.0])
    cov_post = np.linalg.inv(prec_like + prec_prior + prec_gal)
    mean_post = cov_post @ (
        prec_like @ _LIKE_MEAN + np.array([_GAL_MEAN / _GAL_STD**2, 0.0])
    )
    return mean_post, cov_post


def _fit_y_mode():
    """DE mode of the marginalized model == the y mode of the joint model.

    (Profiling DS out of the joint target only adds a y-independent constant
    ``-log(S * sqrt(2 pi))``, so the two modes coincide exactly.)
    """
    result = moasarc.optimize.DifferentialEvolution(
        population_size=32, max_iterations=200, seed=1
    ).maximize(_build_marginal_model())
    return np.asarray(result.position, dtype=float)


def _fitted_ds_block(y1_hat, *, rng_seed=5, n_draws=512, **kwargs):
    """Plan 2.4 MVP: fit the DS block to draws from the conditional prior at
    the mode, r(z|y) ~ r(z|u_hat).  In production these draws come from
    gapmoe's ``sample_physical``; in this toy the conditional is known."""
    rng = np.random.default_rng(rng_seed)
    draws = rng.normal(_DS_A + _DS_B * y1_hat, _DS_S, size=n_draws)
    kwargs.setdefault("scales", (1.0, 3.0))
    return StudentTMixture.from_samples(draws[:, None], df=5.0, **kwargs)


def _weighted_mean_cov(samples, weights):
    mean = weights @ samples
    centered = samples - mean
    cov = (weights[:, None] * centered).T @ centered
    return mean, cov


@pytest.fixture(scope="module")
def smc_results():
    y_mode = _fit_y_mode()
    y_block = StudentTMixture(y_mode, scales=(1.0, 3.0), df=5.0)

    seed_everything(42)
    marginal_result = run_laps_smc(
        _build_marginal_model(),
        y_block,
        random_state=42,
        **_SMC_SETTINGS,
    )

    reference_explicit = ProductReference(
        [
            ([0, 1], y_block),
            ([2], _fitted_ds_block(y_mode[0])),
        ]
    )
    seed_everything(43)
    explicit_result = run_laps_smc(
        _build_explicit_model(),
        reference_explicit,
        random_state=43,
        **_SMC_SETTINGS,
    )
    return {
        "y_mode": y_mode,
        "y_block": y_block,
        "marginal": marginal_result,
        "explicit": explicit_result,
    }


def test_v1_y_marginals_match_each_other_and_analytic(smc_results):
    mean_post, cov_post = _analytic_posterior()

    marg_mean, marg_cov = _weighted_mean_cov(
        smc_results["marginal"]["samples"], smc_results["marginal"]["weights"]
    )
    expl_samples = smc_results["explicit"]["samples"]
    expl_weights = smc_results["explicit"]["weights"]
    assert expl_samples.shape[1] == 3
    expl_mean, expl_cov = _weighted_mean_cov(expl_samples[:, :2], expl_weights)

    # Both routes against the closed form...
    assert marg_mean == pytest.approx(mean_post, abs=0.25)
    assert expl_mean == pytest.approx(mean_post, abs=0.25)
    assert marg_cov == pytest.approx(cov_post, abs=0.4)
    assert expl_cov == pytest.approx(cov_post, abs=0.4)
    # ... and against each other (V1 invariance proper).
    assert expl_mean == pytest.approx(marg_mean, abs=0.25)
    assert expl_cov == pytest.approx(marg_cov, abs=0.4)

    # The explicit route also delivers the DS posterior directly (plan 2.5):
    # marginally DS ~ N(A + B*E[y1], S^2 + B^2*Var[y1]).
    ds_mean = expl_weights @ expl_samples[:, 2]
    ds_var = expl_weights @ (expl_samples[:, 2] - ds_mean) ** 2
    ds_mean_true = _DS_A + _DS_B * mean_post[0]
    ds_var_true = _DS_S**2 + _DS_B**2 * cov_post[0, 0]
    assert ds_mean == pytest.approx(ds_mean_true, abs=0.25)
    assert ds_var == pytest.approx(ds_var_true, rel=0.5)


def test_v3_ds_posterior_conditional_matches_analytic_conditional(smc_results):
    """L never reads DS, so p(DS | y1, data) = N(A + B*y1, S^2) exactly.

    Weighted regression of DS on y1 over the posterior particles must recover
    slope B, intercept A, and residual scatter S.
    """
    samples = smc_results["explicit"]["samples"]
    weights = smc_results["explicit"]["weights"]
    y1 = samples[:, 0]
    ds = samples[:, 2]

    mean_y1 = weights @ y1
    mean_ds = weights @ ds
    var_y1 = weights @ (y1 - mean_y1) ** 2
    cov_y1_ds = weights @ ((y1 - mean_y1) * (ds - mean_ds))

    slope = cov_y1_ds / var_y1
    intercept = mean_ds - slope * mean_y1
    residual_var = weights @ (ds - intercept - slope * y1) ** 2
    residual_std = np.sqrt(residual_var)

    assert slope == pytest.approx(_DS_B, abs=0.2)
    assert intercept == pytest.approx(_DS_A, abs=0.5)
    assert residual_std == pytest.approx(_DS_S, rel=0.35)


def test_var_h_block_decomposition_fitted_vs_bad_ds_block(smc_results):
    """Plan 2.2/5.3: measure Var[h] under q0 and decompose it by block.

    The full-support decomposition of the bridge factor in this toy is exact:

        h(y, DS) = h_y(y) + h_z(y1, DS)
        h_z      = log N(DS; A + B*y1, S^2) - log r_z(DS)

    Measurement design.  The mandatory defensive cover components exist as
    *support insurance*: their far-tail draws carry ``exp(h) ~ 0`` importance
    weight, so SMC anneals them away at negligible cost -- but in a *raw*
    variance they dominate quadratically and swamp the block-quality signal
    (measured here: a default 5% cover pushes Var[h] above 1e5 for *any* z
    block).  The measurement therefore uses the same blocks with the cover
    weight suppressed to 1e-6 and a posterior-scaled (Laplace-like) tier-D
    block, which is exactly the plan-2.4 regime the cancellation claim is
    scoped to; the operational whole-reference number (importance ESS of
    ``w ~ exp(h)``, covers included in the density) is reported alongside.

    Both references share the identical y block -- and, with a shared seed,
    the identical y draws -- so any change in Var[h] is entirely the z
    block's doing.  A prior-fitted DS block should leave a small z
    contribution; a mismatched one (offset by 10 S, 10x too wide) should
    dominate Var[h].
    """
    y_mode = smc_results["y_mode"]
    _, cov_post = _analytic_posterior()
    ds_center = _DS_A + _DS_B * y_mode[0]

    tiny_cover = 1.0e-6
    y_block = StudentTMixture(
        y_mode,
        scales=(1.0,),
        df=5.0,
        base_scale=np.sqrt(np.diag(cov_post)),
        cover_weight=tiny_cover,
    )
    fitted_ds = _fitted_ds_block(y_mode[0], scales=(1.0,), cover_weight=tiny_cover)
    bad_ds = StudentTMixture(
        np.array([ds_center + 10.0 * _DS_S]),
        scales=(1.0,),
        df=5.0,
        base_scale=np.array([10.0 * _DS_S]),
        cover_weight=tiny_cover,
    )

    model = _build_explicit_model()
    n_draws = 4096

    def measure(ds_block, seed=11):
        reference = ProductReference([([0, 1], y_block), ([2], ds_block)])
        draws = reference.sample(n_draws, rng=np.random.default_rng(seed))
        h = build_bridge_factor(model, reference)(draws)
        finite = np.isfinite(h)
        h_z = (
            _log_normal(draws[:, 2], _DS_A + _DS_B * draws[:, 0], _DS_S)
            - ds_block.log_prob(draws[:, 2:3])
        )
        # Importance ESS fraction of w ~ exp(h): the number pocoMC's very
        # first temperature step effectively sees.  Rejected draws get w = 0.
        log_w = np.where(finite, h, -np.inf)
        log_w = log_w - log_w[finite].max()
        w = np.exp(log_w)
        ess_fraction = float(w.sum() ** 2 / (np.square(w).sum() * n_draws))
        return {
            "draws": draws,
            "finite": finite,
            "h": h,
            "h_z": h_z,
            "var_h": float(np.var(h[finite])),
            "var_h_z": float(np.var(h_z[finite])),
            "var_h_y": float(np.var((h - h_z)[finite])),
            "ess_fraction": ess_fraction,
            "reject_fraction": float(1.0 - finite.mean()),
        }

    fitted = measure(fitted_ds)
    bad = measure(bad_ds)

    # Same seed + same y block listed first => identical y draws; the y-part
    # of h is therefore literally the same sample in both measurements.
    assert np.allclose(fitted["draws"][:, :2], bad["draws"][:, :2])

    template = (
        "  %-16s Var[h]=%10.4f  Var[h_y]=%8.4f  Var[h_z]=%10.4f  "
        "ESS=%6.4f  reject=%.4f"
    )
    print("\nVar[h] block decomposition (n=%d draws):" % n_draws)
    for label, stats in (("fitted DS block:", fitted), ("bad DS block:", bad)):
        print(
            template
            % (
                label,
                stats["var_h"],
                stats["var_h_y"],
                stats["var_h_z"],
                stats["ess_fraction"],
                stats["reject_fraction"],
            )
        )

    # Support sanity: essentially nothing may be rejected in this regime.
    assert fitted["reject_fraction"] < 0.05
    assert bad["reject_fraction"] < 0.05

    # The efficiency claim: the prior-fitted DS block leaves a small z
    # contribution, the mismatched one blows Var[h] up (well beyond the
    # required ~2x margin).
    assert fitted["var_h_z"] < 50.0
    assert bad["var_h_z"] > 2.0 * fitted["var_h_z"]
    assert bad["var_h"] > 2.0 * fitted["var_h"]
    assert fitted["ess_fraction"] > bad["ess_fraction"]

    # Block attribution: the y contribution is unchanged between the two
    # references (identical y draws), so the Var[h] gap is the z block's.
    # Compare the h_y = h - h_z samples pointwise on the common finite mask
    # (the two references reject slightly different z tails).
    common = fitted["finite"] & bad["finite"]
    h_y_fitted = (fitted["h"] - fitted["h_z"])[common]
    h_y_bad = (bad["h"] - bad["h_z"])[common]
    assert np.allclose(h_y_fitted, h_y_bad, rtol=0.0, atol=1.0e-9)
