"""Explicit theta-star sampling mode: exactness and V1 marginal invariance.

The explicit mode (plan .note/LAPS-SMC_hybrid_parameterization_plan.md section
4, checklist H2-1/H2-3) promotes ``log(theta*)`` to an explicitly sampled
coordinate.  Its target factorizes as

    L(d|y) * prior(y) * R(x|y) * g(exp(x)),        x = log(theta*)

with ``R(x|y) = E_{Fs ~ p(Fs|y,d)}[ Normal(x; c(Fs), sigma(Fs)) ]`` the
flux-conditional relation density and ``g`` the same Galactic weight the
quadrature mode averages over its Sobol pushforward.  Because

    int R(x|y) g(exp(x)) dx = E_{Fs} E_{z~N(0,1)}[ g(exp(c + sigma z)) ]

the marginal over ``x`` is exactly the quadrature-mode target: same integral,
restructured.  These tests pin that equality analytically (degenerate flux
conditional), by numeric integration, end-to-end through ``run_laps_smc``
(V1), and as a component-level no-double-counting decomposition.
"""

import math

import numpy as np
import pytest

import moasarc

from _pocomc_seed import seed_everything

jnp = pytest.importorskip("jax.numpy")
scipy_stats = pytest.importorskip("scipy.stats")


def _linear_curve(times, values):
    return 1.0 + values["slope"] * np.asarray(times)


# Relation: theta* is lognormal around Fs * 1e-3 with constant scatter.
_RELATION_SIGMA = 0.1


def _relation(fluxes):
    return jnp.log(fluxes["d"]["Fs"] * 1.0e-3), jnp.asarray(_RELATION_SIGMA)


class _LogGaussianGalaxy:
    """Analytic Galactic stand-in: Gaussian in log(theta*), coupled to slope.

    log g(theta*) = -0.5 * ((log(theta*) - M0 - COUPLING * slope) / S)**2

    Gaussian-in-log form keeps every integral in these tests closed-form.
    """

    names = ("slope",)
    M0 = math.log(0.1)
    COUPLING = 0.5
    S = 0.3

    def log_center(self, slope):
        return self.M0 + self.COUPLING * slope

    def log_density(self, theta, *, context=None):
        z = (jnp.log(context["thS"]) - (self.M0 + self.COUPLING * theta[0])) / self.S
        return -0.5 * z * z

    def sample_physical(self, theta, *, context=None, rng=None):
        del rng
        return {"ML": theta[0] * context["thS"]}

    def log_density_and_physical(self, theta, *, uniforms, context=None):
        del uniforms
        return self.log_density(theta, context=context), {
            "ML": theta[0] * context["thS"]
        }


_TRUE_SLOPE = 0.2
_TRUE_FS = 100.0
_TRUE_FB = 5.0
_ERR = 2.0


def _dataset(noisy):
    time = np.linspace(-1.0, 1.0, 16)
    flux = _TRUE_FS * _linear_curve(time, {"slope": _TRUE_SLOPE}) + _TRUE_FB
    if noisy:
        flux = flux + np.random.default_rng(11).normal(scale=_ERR, size=len(time))
    return moasarc.Dataset(time, flux, np.full(len(time), _ERR), "d")


def _build_model(mode, *, flux_mode, samples=64, data=None):
    model = moasarc.Model(
        light_curve=_linear_curve, data=data if data is not None else _dataset(True)
    )
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    if mode == "explicit":
        model.param("log_thetaS", moasarc.Flat(-8.0, 2.0))
    model.likelihood("gaussian", flux=flux_mode)
    model.theta_star(_relation, samples=samples, seed=0, mode=mode)
    model.galactic_prior(_LogGaussianGalaxy(), context={})
    return model


_LOG_PRIOR_SLOPE = -math.log(2.0)  # Uniform(-1, 1)


def _analytic_convolution(c, sigma, m, s):
    """log of int Normal(x; c, sigma) * exp(-0.5 ((x - m)/s)^2) dx."""
    return 0.5 * math.log(s * s / (s * s + sigma * sigma)) - 0.5 * (c - m) ** 2 / (
        s * s + sigma * sigma
    )


def _scale_marginal_log_likelihood(dataset, slope):
    """Independent reimplementation of the flux='marginalize' likelihood."""
    magnification = _linear_curve(dataset.time, {"slope": slope})
    weights = 1.0 / np.square(dataset.flux_err)
    sw = float(np.sum(weights))
    swa = float(weights @ magnification)
    swa2 = float(weights @ np.square(magnification))
    swf = float(weights @ dataset.flux)
    swaf = float(weights @ (magnification * dataset.flux))
    determinant = swa2 * sw - swa * swa
    fs = (swaf * sw - swa * swf) / determinant
    fb = (swa2 * swf - swa * swaf) / determinant
    residual = dataset.flux - fs * magnification - fb
    chi2 = float(weights @ np.square(residual))
    dof = len(dataset.time) - 2
    value = -0.5 * dof * math.log(chi2) - 0.5 * math.log(determinant)
    scale = math.sqrt(chi2 / dof * sw / determinant)
    return value, fs, scale, float(dof)


def test_pointwise_exactness_with_degenerate_flux_conditional():
    """Perfect data + flux='fit': every factor is closed-form in both modes."""
    galaxy = _LogGaussianGalaxy()
    data = _dataset(False)
    quadrature = _build_model("quadrature", flux_mode="fit", samples=4096, data=data)
    explicit = _build_model("explicit", flux_mode="fit", samples=4096, data=data)

    # With noiseless data the fit is exact: Fs = 100, chi2 = 0, L = 0.
    c = math.log(_TRUE_FS * 1.0e-3)
    m = galaxy.log_center(_TRUE_SLOPE)
    analytic_marginal = _LOG_PRIOR_SLOPE + _analytic_convolution(
        c, _RELATION_SIGMA, m, galaxy.S
    )

    # Quadrature mode approaches the analytic marginal at Sobol-QMC accuracy.
    assert quadrature.log_prob([_TRUE_SLOPE]) == pytest.approx(
        analytic_marginal, abs=5.0e-4
    )

    # Explicit mode is analytic pointwise: prior + L + Normal(x; c, sigma)
    # in log-space + pointwise Galactic weight.  No Jacobian appears.  The
    # relation moments and Galactic weight run under JAX's default float32,
    # so agreement is at single precision, not 1e-9.
    for x in (c, c - 0.15, c + 0.4):
        expected = (
            _LOG_PRIOR_SLOPE
            + 0.0
            + scipy_stats.norm.logpdf(x, loc=c, scale=_RELATION_SIGMA)
            + (-0.5 * ((x - m) / galaxy.S) ** 2)
        )
        assert explicit.log_prob([_TRUE_SLOPE, x]) == pytest.approx(
            expected, abs=1.0e-5
        )

    # The numeric x-marginal of the explicit target reproduces the same
    # analytic value, hence the quadrature target: V1 in collapsed form.
    grid = np.linspace(c - 1.5, c + 1.5, 4001)
    log_values = np.array(
        [explicit.log_prob([_TRUE_SLOPE, x]) for x in grid]
    )
    shift = np.max(log_values)
    numeric_marginal = shift + math.log(
        np.trapz(np.exp(log_values - shift), grid)
    )
    assert numeric_marginal == pytest.approx(analytic_marginal, abs=1.0e-5)
    assert numeric_marginal == pytest.approx(
        quadrature.log_prob([_TRUE_SLOPE]), abs=5.0e-4
    )


def test_no_double_counting_component_breakdown():
    """Explicit target == likelihood + relation + galactic + priors, exactly."""
    galaxy = _LogGaussianGalaxy()
    data = _dataset(True)
    model = _build_model("explicit", flux_mode="marginalize", data=data)
    slope = 0.21
    x = math.log(0.1) + 0.05
    theta = [slope, x]

    components, kinds = model.log_prob_component_breakdown(theta)
    assert set(components) == {
        "prior_and_jacobian",
        "light_curve_likelihood",
        "theta_star",
        "galactic_prior",
        "total",
    }

    # Flat prior and identity transform contribute exactly zero for the
    # explicit coordinate: only the slope's Uniform prior remains.
    assert components["prior_and_jacobian"] == _LOG_PRIOR_SLOPE
    assert moasarc.Flat(-8.0, 2.0).log_prob(123.0) == 0.0

    # Likelihood: independent reimplementation of the scale-marginal algebra.
    likelihood, fs, scale, dof = _scale_marginal_log_likelihood(data, slope)
    assert components["light_curve_likelihood"] == pytest.approx(
        likelihood, abs=1.0e-9
    )

    # Galactic factor: pointwise analytic weight at thS = exp(x), evaluated
    # through the jitted JAX path (float32 precision).
    expected_galactic = -0.5 * ((x - galaxy.log_center(slope)) / galaxy.S) ** 2
    assert components["galactic_prior"] == pytest.approx(
        expected_galactic, abs=1.0e-6
    )

    # Relation term: flux-conditional average of Normal(x; c(Fs), sigma),
    # recomputed independently from the public pushforward hook (H2-2).
    pushforward = model.theta_star_pushforward(theta)
    conditional = pushforward["conditionals"]["d"]
    assert conditional["df"] == dof
    assert conditional["mean"] == pytest.approx(fs, abs=1.0e-9)
    assert conditional["scale"] == pytest.approx(scale, abs=1.0e-9)
    log_pdfs = scipy_stats.norm.logpdf(
        x, loc=pushforward["log_centers"], scale=pushforward["log_sigmas"]
    )
    expected_relation = float(
        np.logaddexp.reduce(log_pdfs) - math.log(len(log_pdfs))
    )
    assert components["theta_star"] == pytest.approx(expected_relation, abs=1.0e-6)

    # The pushforward draws follow the declared relation moments (float32:
    # the relation runs under JAX's default precision).
    assert pushforward["log_centers"] == pytest.approx(
        np.log(pushforward["flux_draws"]["d"] * 1.0e-3), abs=1.0e-6
    )
    np.testing.assert_allclose(pushforward["log_sigmas"], _RELATION_SIGMA, atol=1.0e-7)

    # Total reassembles exactly; kinds classify the pieces correctly.
    assert components["total"] == pytest.approx(
        components["prior_and_jacobian"]
        + components["light_curve_likelihood"]
        + components["theta_star"]
        + components["galactic_prior"],
        abs=1.0e-9,
    )  # pure float64 re-summation of the recorded components: tight tolerance
    assert kinds["likelihood"] == pytest.approx(
        components["light_curve_likelihood"], abs=1.0e-12
    )
    assert kinds["prior"] == pytest.approx(
        components["prior_and_jacobian"]
        + components["theta_star"]
        + components["galactic_prior"],
        abs=1.0e-9,
    )

    # Batch and scalar paths agree (jitted pointwise galactic evaluation).
    assert model.log_prob_batch([theta])[0] == pytest.approx(
        components["total"], abs=1.0e-6
    )


def test_v1_marginal_invariance_between_quadrature_and_explicit_modes():
    """The y-marginal posterior agrees between the two modes (plan section 8 V1)."""
    pytest.importorskip("pocomc")
    from moasarc.laps import StudentTMixture, run_laps_smc

    data = _dataset(True)
    quadrature = _build_model("quadrature", flux_mode="marginalize", data=data)
    explicit = _build_model("explicit", flux_mode="marginalize", data=data)

    x0 = math.log(0.1)
    quadrature_reference = StudentTMixture(
        np.asarray([_TRUE_SLOPE]),
        scales=(1.0, 3.0),
        base_scale=np.asarray([0.05]),
        df=5.0,
    )
    # The x-block scale mirrors the relation scatter (what H2-2's
    # FluxConditionalBlock automates): a 0.3-wide block over a 0.1-wide
    # posterior leaves too few effective particles at these cheap settings.
    explicit_reference = StudentTMixture(
        np.asarray([_TRUE_SLOPE, x0]),
        scales=(1.0, 3.0),
        base_scale=np.asarray([0.05, 0.12]),
        df=5.0,
    )

    settings = dict(
        n_total=1024,
        n_evidence=0,
        progress=False,
        n_effective=256,
        n_active=128,
        precondition=False,
    )
    seed_everything(3)
    result_q = run_laps_smc(
        quadrature, quadrature_reference, random_state=3, **settings
    )
    seed_everything(4)
    result_e = run_laps_smc(explicit, explicit_reference, random_state=4, **settings)

    def moments(result, column):
        samples = result["samples"][:, column]
        weights = result["weights"]
        mean = float(weights @ samples)
        std = math.sqrt(float(weights @ (samples - mean) ** 2))
        return mean, std

    mean_q, std_q = moments(result_q, 0)
    mean_e, std_e = moments(result_e, 0)

    assert np.isfinite(result_q["log_target"]).all()
    assert np.isfinite(result_e["log_target"]).all()
    # Loose MC tolerance: the slope posterior width is ~1e-2, both runs carry
    # a few hundred effective samples.
    assert mean_e == pytest.approx(mean_q, abs=4.0 * std_q / math.sqrt(50.0))
    assert std_e == pytest.approx(std_q, rel=0.5)

    # The explicit run yields the theta-star posterior directly as particles,
    # centered where the relation and the Galactic density overlap.  The
    # relation center c(slope) = log(fs_fit(slope) * 1e-3) inherits the strong
    # slope-flux degeneracy of the linear curve (d log fs / d slope ~ -5), so
    # the *marginal* x posterior is much wider than the fixed-slope
    # conditional: only the conditional structure (regression residual) has
    # the analytic precision-weighted width.
    x_mean, x_std = moments(result_e, 1)
    galaxy = _LogGaussianGalaxy()
    fs_hat = _scale_marginal_log_likelihood(data, mean_e)[1]
    c_hat = math.log(fs_hat * 1.0e-3)
    prior_m = galaxy.log_center(mean_e)
    prec_rel = 1.0 / _RELATION_SIGMA**2
    prec_gal = 1.0 / galaxy.S**2
    precision = prec_rel + prec_gal
    expected_x = (c_hat * prec_rel + prior_m * prec_gal) / precision
    assert x_mean == pytest.approx(expected_x, abs=0.1)

    # Conditional structure: weighted regression of x on slope must recover
    # the precision-weighted blend of the relation's flux-degeneracy slope
    # and the Galactic coupling, with the analytic conditional residual.
    delta = 0.01
    dcds = (
        math.log(_scale_marginal_log_likelihood(data, mean_e + delta)[1])
        - math.log(_scale_marginal_log_likelihood(data, mean_e - delta)[1])
    ) / (2.0 * delta)
    expected_reg = (dcds * prec_rel + galaxy.COUPLING * prec_gal) / precision
    slopes = result_e["samples"][:, 0]
    xs = result_e["samples"][:, 1]
    weights_e = result_e["weights"]
    s_mean = float(weights_e @ slopes)
    s_var = float(weights_e @ (slopes - s_mean) ** 2)
    covariance = float(weights_e @ ((slopes - s_mean) * (xs - x_mean)))
    reg = covariance / s_var
    residual_std = math.sqrt(
        max(float(weights_e @ (xs - x_mean - reg * (slopes - s_mean)) ** 2), 0.0)
    )
    assert reg == pytest.approx(expected_reg, rel=0.3)
    assert residual_std == pytest.approx(math.sqrt(1.0 / precision), rel=0.5)

    # And the marginal width is the degeneracy-broadened prediction.
    expected_marginal_std = math.sqrt(1.0 / precision + expected_reg**2 * s_var)
    assert x_std == pytest.approx(expected_marginal_std, rel=0.4)


def test_explicit_mode_sample_physical_conditions_on_sampled_theta_star():
    model = _build_model("explicit", flux_mode="marginalize")
    x = math.log(0.1) + 0.02
    theta = [0.2, x]
    physical = model.sample_physical(theta, rng=np.random.default_rng(5))
    assert physical["thetaS"] == pytest.approx(math.exp(x), abs=1.0e-12)
    assert physical["ML"] == pytest.approx(0.2 * math.exp(x), rel=1.0e-6)

    batch = model.sample_physical_batch(
        [theta, [0.21, x + 0.1]], rng=np.random.default_rng(6)
    )
    assert [row["thetaS"] for row in batch] == pytest.approx(
        [math.exp(x), math.exp(x + 0.1)], rel=1.0e-6
    )
    assert [row["ML"] for row in batch] == pytest.approx(
        [0.2 * math.exp(x), 0.21 * math.exp(x + 0.1)], rel=1.0e-6
    )


def test_explicit_mode_api_guards():
    # Unknown mode rejected.
    model = moasarc.Model(light_curve=_linear_curve, data=_dataset(False))
    with pytest.raises(ValueError, match="quadrature.*explicit"):
        model.theta_star(_relation, mode="bogus")

    # Missing explicit coordinate produces a actionable error, not a KeyError.
    unregistered = moasarc.Model(light_curve=_linear_curve, data=_dataset(False))
    unregistered.param("slope", moasarc.Uniform(-1.0, 1.0))
    unregistered.likelihood("gaussian", flux="fit")
    unregistered.theta_star(_relation, mode="explicit")
    unregistered.galactic_prior(_LogGaussianGalaxy(), context={})
    with pytest.raises(RuntimeError, match="Flat"):
        unregistered.log_prob([0.2])

    # Only one theta-star term per model, regardless of mode.
    with pytest.raises(RuntimeError, match="already configured"):
        unregistered.theta_star(_relation)

    # A fixed explicit coordinate is a legitimate degenerate configuration.
    fixed = moasarc.Model(light_curve=_linear_curve, data=_dataset(False))
    fixed.param("slope", moasarc.Uniform(-1.0, 1.0))
    fixed.fixed("log_thetaS", math.log(0.1))
    fixed.likelihood("gaussian", flux="fit")
    fixed.theta_star(_relation, mode="explicit")
    fixed.galactic_prior(_LogGaussianGalaxy(), context={})
    assert np.isfinite(fixed.log_prob([_TRUE_SLOPE]))

    # Flat prior semantics: zero density everywhere, advisory bounds.
    flat = moasarc.Flat(-3.0, 4.0)
    assert flat.bounds() == (-3.0, 4.0)
    assert flat.log_prob(-100.0) == 0.0
    with pytest.raises(ValueError):
        moasarc.Flat(2.0, 1.0)


def test_quadrature_mode_pushforward_hook_matches_explicit_mode():
    """The H2-2 hook returns identical draws for both modes at the same y."""
    data = _dataset(True)
    quadrature = _build_model("quadrature", flux_mode="marginalize", data=data)
    explicit = _build_model("explicit", flux_mode="marginalize", data=data)

    push_q = quadrature.theta_star_pushforward([0.2])
    push_e = explicit.theta_star_pushforward([0.2, math.log(0.1)])
    np.testing.assert_allclose(
        push_q["flux_draws"]["d"], push_e["flux_draws"]["d"], rtol=0, atol=0
    )
    np.testing.assert_allclose(
        push_q["log_theta_star"], push_e["log_theta_star"], rtol=0, atol=0
    )
    assert push_q["conditionals"]["d"] == push_e["conditionals"]["d"]

    # The quadrature-mode integration consumes exactly these draws: the
    # pushforward is the proposal-side reuse of the target-side machinery.
    values, context, _ = quadrature._prepare([0.2])
    for term in sorted(quadrature._terms, key=lambda item: item.priority):
        term.evaluate(values, context)
        if "theta_star_samples" in context.artifacts:
            break
    np.testing.assert_allclose(
        np.log(context.artifacts["theta_star_samples"]),
        push_q["log_theta_star"],
        rtol=1.0e-12,
    )
