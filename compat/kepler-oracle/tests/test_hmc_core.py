import math

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import moasarc
from moasarc.parameterization import (
    _TEHubBlock,
    build_parameterization,
    fit_conditional_parallax,
    galactic_tangent_basis,
)


def test_scalar_supports_are_parameterized_by_moasarc():
    model = moasarc.BayesModel()
    model.prior("location", moasarc.Normal(2.0, 0.5))
    model.prior("scale", moasarc.LogUniform(0.1, 10.0))
    model.prior("fraction", moasarc.Uniform(0.0, 1.0))

    @model.likelihood
    def likelihood(location, scale, fraction):
        return -0.5 * ((location - 2.2) / scale) ** 2 + jnp.log(fraction)

    target = model.compile()
    values = target.decode(target.initial_position)
    assert values["location"] == pytest.approx(2.0)
    assert values["scale"] == pytest.approx(1.0)
    assert values["fraction"] == pytest.approx(0.5)
    assert target.coordinate_names == (
        "z_location",
        "z_log_bounded_scale",
        "z_bounded_fraction",
    )
    assert target.check_gradients().finite


def test_free_form_reparameterization_is_removed():
    model = moasarc.BayesModel()
    with pytest.raises(TypeError, match="managed by moasarc"):
        model.prior("tE", moasarc.LogUniform(1.0, 100.0), transform="log")
    model.prior("tE", moasarc.LogUniform(1.0, 100.0))
    with pytest.raises(AttributeError, match="removed"):
        model.reparam("tE")


def test_compile_accepts_physical_initial_values_without_fixing_them():
    model = moasarc.BayesModel()
    assert not hasattr(model, "set_param")
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * x**2

    target = model.compile(initial_values={"x": 2.5})
    assert target.decode(target.initial_position)["x"] == pytest.approx(2.5)
    assert model.param_names == ["x"]


def test_compile_accepts_a_complete_initial_value_mapping():
    model = moasarc.BayesModel()
    model.prior("x", moasarc.Normal(0.0, 1.0))
    model.prior("y", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x, y):
        return -0.5 * (x**2 + y**2)

    target = model.compile(initial_values={"x": 1.5, "y": -2.0})
    values = target.decode(target.initial_position)
    assert values["x"] == pytest.approx(1.5)
    assert values["y"] == pytest.approx(-2.0)


def test_initial_values_are_strictly_sampled_parameter_initialization():
    model = moasarc.BayesModel()
    model.prior("x", moasarc.Uniform(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * x**2

    with pytest.raises(ValueError, match="strictly inside"):
        model.compile(initial_values={"x": 1.5})

    model = moasarc.BayesModel()
    model.prior("x", moasarc.Normal(0.0, 1.0))
    model.fixed("y", 2.0)

    @model.likelihood
    def likelihood_with_fixed(x, y):
        return -0.5 * (x - y) ** 2

    with pytest.raises(ValueError, match="unknown model parameters: y"):
        model.compile(initial_values={"y": 3.0})


def test_decoded_hmc_samples_exclude_fixed_parameters():
    model = moasarc.BayesModel()
    model.prior("x", moasarc.Normal(0.0, 1.0))
    model.fixed("offset", 2.0)

    @model.likelihood
    def likelihood(x, offset):
        return -0.5 * (x - offset) ** 2

    target = model.compile()
    positions = np.broadcast_to(target.initial_position, (1, 3, target.dimension))
    assert set(target.decode_samples(positions)) == {"x"}


def test_lb_logpolar_chart_is_single_turn_and_has_the_correct_jacobian():
    event = moasarc.Event("", sky=moasarc.SkyCoord(267.0, -34.0))
    model = moasarc.BayesModel(event=event)
    model.prior("piEN", moasarc.Normal(0.0, 1.0))
    model.prior("piEE", moasarc.Normal(0.0, 1.0))
    @model.likelihood
    def likelihood(piEN, piEE):
        return -0.5 * (piEN**2 + piEE**2)

    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(parallax="lb_logpolar"),
        initial_values={"piEN": 0.12, "piEE": -0.07},
    )
    position = jnp.asarray([0.35, -0.8])
    decoded, logdet = target.parameterization.decode(position)
    physical = jnp.stack((decoded["piEN"], decoded["piEE"]))
    jacobian = jax.jacrev(
        lambda z: jnp.stack(
            tuple(target.parameterization.decode(z)[0][name] for name in ("piEN", "piEE"))
        )
    )(position)
    assert float(logdet) == pytest.approx(
        float(jnp.linalg.slogdet(jacobian)[1]), rel=2e-6
    )
    roundtrip = target.encode({"piEN": float(physical[0]), "piEE": float(physical[1])})
    np.testing.assert_allclose(roundtrip, position, rtol=2e-6, atol=2e-6)


def _joint_gaussian_model(k_bounds=None):
    times = np.linspace(-0.15, 0.15, 6)
    event = moasarc.Event("flux-priors")
    for name in ("I", "H"):
        event.add(
            moasarc.LightCurveData(
                times, np.ones(times.size), np.full(times.size, 0.03), name=name
            )
        )
    model = moasarc.BayesModel(event=event, engine="vbm")
    model.prior("t0", moasarc.Normal(0.0, 0.1))
    for name, value in {
        "tE": 1.0, "u0": 0.2, "alpha": 0.3, "s": 1.2, "q": 0.1, "rho": 0.01
    }.items():
        model.fixed(name, value)
    model.photometry(reference="I")
    if k_bounds is not None:
        k_min, k_max = k_bounds
        model.photometry.k("I", moasarc.dist.LogUniform(k_min, k_max))
    model.likelihood("gaussian")
    return model


def test_joint_flux_priors_are_invariant_and_error_scale_is_improper_by_default():
    model = _joint_gaussian_model()
    priors = {parameter.name: parameter.prior for parameter in model._parameters}

    # Source fluxes and their ratios are flat-in-log (scale parameters); the
    # blend is flat-in-linear (a location parameter that may go negative).  No
    # weak Normal prior is allowed to leak onto a flux or error-scale coordinate.
    # k is improper by default too -- a light curve's own chi-square
    # information already identifies it; a bounded prior is opt-in tuning,
    # not default.
    for dataset in ("I", "H"):
        assert isinstance(priors[f"Fs_{dataset}"], moasarc.dist.LogFlat)
        assert isinstance(priors[f"Fb_{dataset}"], moasarc.dist.Flat)
        assert not isinstance(priors[f"Fb_{dataset}"], moasarc.dist.Normal)
        k_prior = priors[f"k_{dataset}"]
        assert isinstance(k_prior, moasarc.dist.LogFlat)

    try:
        target = model.compile()
    except ModuleNotFoundError as error:
        pytest.skip(str(error))

    # The parameterization Jacobian must be exact: slogdet of the full decode
    # Jacobian equals the reported logdet.  For the reference/ratio source-flux
    # chart this is what makes the prior genuinely flat in absolute log-flux
    # (Jacobian sum_i log Fs_i) with no reference-dataset asymmetry.
    sampled_names = tuple(target.parameterization.decode(target.initial_position)[0])

    def decode_all(z):
        values, _logdet = target.parameterization.decode(z)
        return jnp.stack(tuple(jnp.asarray(values[name]) for name in sampled_names))

    position = jnp.asarray(target.initial_position, dtype=float) + 0.05
    _values, logdet = target.parameterization.decode(position)
    jacobian = jax.jacrev(decode_all)(position)
    assert float(logdet) == pytest.approx(
        float(jnp.linalg.slogdet(jacobian)[1]), rel=2e-6
    )


def test_joint_error_scale_box_must_straddle_unity():
    with pytest.raises(ValueError, match="lower bound must be positive|must exceed"):
        _joint_gaussian_model(k_bounds=(-0.2, 4.0))
    model = _joint_gaussian_model(k_bounds=(0.5, 2.0))
    priors = {parameter.name: parameter.prior for parameter in model._parameters}
    lower, upper = priors["k_I"].bounds()
    assert (lower, upper) == pytest.approx((0.5, 2.0))


def _joint_gaussian_model_with_errs(errs, jitter=True, configure=None):
    times = np.linspace(-0.15, 0.15, 6)
    event = moasarc.Event("jitter")
    for name, err in errs.items():
        event.add(
            moasarc.LightCurveData(
                times, np.ones(times.size), np.full(times.size, err), name=name
            )
        )
    model = moasarc.BayesModel(event=event, engine="vbm")
    model.prior("t0", moasarc.Normal(0.0, 0.1))
    for name, value in {
        "tE": 1.0, "u0": 0.2, "alpha": 0.3, "s": 1.2, "q": 0.1, "rho": 0.01
    }.items():
        model.fixed(name, value)
    model.photometry(reference=next(iter(errs)))
    if jitter:
        for name in errs:
            model.photometry.jitter(name)
    if configure is not None:
        configure(model)
    model.likelihood("gaussian")
    return model


def test_jitter_off_by_default_keeps_k_improper_and_unbounded():
    model = _joint_gaussian_model_with_errs({"I": 0.03, "H": 0.03}, jitter=False)
    names = set(model.param_names)
    assert "phi_I" not in names and "phi_H" not in names
    priors = {parameter.name: parameter.prior for parameter in model._parameters}
    assert isinstance(priors["k_I"], moasarc.dist.LogFlat)


def test_jitter_adds_independent_per_dataset_phi_with_uniform_prior():
    model = _joint_gaussian_model_with_errs({"I": 0.03, "H": 0.05}, jitter=True)
    assert "phi_I" in model.param_names
    assert "phi_H" in model.param_names
    priors = {parameter.name: parameter.prior for parameter in model._parameters}
    for name in ("phi_I", "phi_H"):
        prior = priors[name]
        assert isinstance(prior, moasarc.dist.Uniform)
        lower, upper = prior.bounds()
        assert (lower, upper) == pytest.approx((0.0, math.pi / 2.0))
    # k stays improper and untouched by the addition of phi.
    for name in ("k_I", "k_H"):
        assert isinstance(priors[name], moasarc.dist.LogFlat)


def test_jitter_can_be_configured_independently_per_dataset():
    model = _joint_gaussian_model_with_errs(
        {"I": 0.03, "H": 0.05},
        jitter=False,
        configure=lambda model: model.photometry.jitter("H"),
    )
    assert "phi_H" in model.param_names
    assert "phi_I" not in model.param_names


def _single_dataset_model():
    data = moasarc.LightCurveData(
        np.linspace(-0.1, 0.1, 4), np.ones(4), np.full(4, 0.03), name="I"
    )
    return moasarc.BayesModel(data=data, engine="vbm")


def test_k_can_be_fixed_and_bounded_prior_is_still_opt_in():
    model_off = _single_dataset_model()
    model_off.photometry(reference="I")
    model_off.photometry.k("I", fix=1.0)
    assert "k_I" not in model_off.param_names
    assert model_off._fixed["k_I"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="not both"):
        bad = _single_dataset_model()
        bad.photometry(reference="I")
        bad.photometry.k("I", moasarc.dist.LogUniform(0.5, 2.0), fix=1.0)

    with pytest.raises(ValueError, match="not present"):
        stray = _single_dataset_model()
        stray.photometry(reference="I")
        stray.photometry.k("nope", fix=1.0)

    model_boxed = _joint_gaussian_model(k_bounds=(0.5, 2.0))
    priors = {parameter.name: parameter.prior for parameter in model_boxed._parameters}
    k_prior = priors["k_I"]
    assert isinstance(k_prior, moasarc.dist.LogUniform)
    lower, upper = k_prior.bounds()
    assert (lower, upper) == pytest.approx((0.5, 2.0))


def test_k_per_dataset_configuration_is_independent():
    model = _joint_gaussian_model_with_errs(
        {"I": 0.03, "H": 0.03},
        jitter=False,
        configure=lambda model: model.photometry.k(
            "H", moasarc.dist.LogUniform(0.5, 2.0)
        ),
    )
    priors = {parameter.name: parameter.prior for parameter in model._parameters}
    assert isinstance(priors["k_I"], moasarc.dist.LogFlat)
    assert isinstance(priors["k_H"], moasarc.dist.LogUniform)


def test_jitter_error_reduces_exactly_to_k_scaling_at_phi_zero():
    from moasarc.photometry import _PhotometricNoise

    noise = _PhotometricNoise.defaults(("I",))
    noise.set_jitter_prior("I", moasarc.dist.Uniform(0.0, math.pi / 2.0), sigma_star=0.03)

    class _Data:
        name = "I"
        effective_flux_err = np.array([0.03, 0.03, 0.03])

    values = {"k_I": 1.7, "phi_I": 0.0}
    result = np.asarray(noise.error(_Data(), values))
    expected = 1.7 * _Data.effective_flux_err
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_jitter_is_genuinely_independent_across_datasets():
    from moasarc.photometry import _PhotometricNoise

    noise = _PhotometricNoise.defaults(("I", "H"))
    noise.set_jitter_prior("I", moasarc.dist.Uniform(0.0, math.pi / 2.0), sigma_star=0.02)
    # H never gets a jitter prior at all -- no phi_H parameter, no floor.

    class _Data:
        def __init__(self, name):
            self.name = name
            self.effective_flux_err = np.array([0.02, 0.02])

    values = {
        "k_I": 1.0, "phi_I": math.pi / 3.0,
        "k_H": 1.0,
    }
    err_i = np.asarray(noise.error(_Data("I"), values))
    err_h = np.asarray(noise.error(_Data("H"), values))
    # H has no phi at all -- unaffected by I's large phi, no cross-talk.
    np.testing.assert_allclose(err_h, [0.02, 0.02], rtol=1e-12)
    assert np.all(err_i > err_h)


def test_jitter_requires_positive_effective_errors_to_form_sigma_star():
    model = _single_dataset_model()
    model.data.effective_flux_err = np.zeros_like(model.data.effective_flux_err)
    model.photometry(reference="I")
    with pytest.raises(ValueError, match="sigma_star"):
        model.photometry.jitter("I")


def test_numerics_hardens_contour_tolerance_only_where_unset():
    from moasarc.physics import HMC_CONTOUR_RELTOL, HMC_CONTOUR_TOL

    default = moasarc.Numerics()
    assert default.tol is None and default.reltol is None
    hardened = default.hardened_for_hmc()
    assert hardened.tol == pytest.approx(HMC_CONTOUR_TOL)
    assert hardened.reltol == pytest.approx(HMC_CONTOUR_RELTOL)
    assert hardened.finite_source == default.finite_source

    # An explicit tolerance is never overridden.
    explicit = moasarc.Numerics(tol=1e-4, reltol=1e-4).hardened_for_hmc()
    assert (explicit.tol, explicit.reltol) == pytest.approx((1e-4, 1e-4))
    assert moasarc.Numerics.for_hmc(finite_source="point").tol == pytest.approx(
        HMC_CONTOUR_TOL
    )


def test_joint_likelihood_curve_gets_the_hmc_contour_tolerance():
    from moasarc.physics import HMC_CONTOUR_TOL

    model = _joint_gaussian_model()
    # model.numerics (the predict/plot path) keeps the user's choice untouched.
    assert model.numerics.tol is None
    try:
        curve = model._likelihood_terms()[0].curve
    except ModuleNotFoundError as error:
        pytest.skip(str(error))
    assert float(curve._curve.Tol) == pytest.approx(HMC_CONTOUR_TOL)


def _joint_gp_model(kernel="matern32", **gp_options):
    rng = np.random.default_rng(7)
    times = np.sort(rng.uniform(-6.0, 6.0, 48))
    event = moasarc.Event("gp-core")
    for name in ("I", "H"):
        flux = 1.0 + 0.04 * rng.standard_normal(times.size)
        event.add(
            moasarc.LightCurveData(
                times, flux, np.full(times.size, 0.03), name=name
            )
        )
    model = moasarc.BayesModel(event=event, engine="vbm")
    model.prior("t0", moasarc.Normal(0.0, 0.1))
    for name, value in {
        "tE": 20.0, "u0": 0.2, "alpha": 0.3, "s": 1.2, "q": 0.1, "rho": 0.01
    }.items():
        model.fixed(name, value)
    model.photometry(reference="I")
    model.likelihood("gp", kernel=kernel, **gp_options)
    return model


def test_gp_likelihood_declares_hypers_and_has_a_finite_gradient():
    model = _joint_gp_model(kernel="sho")
    assert "gp_log_amp" in model.param_names
    assert "gp_log_scale" in model.param_names
    assert "gp_log_quality" in model.param_names  # SHO-only hyper
    # Fluxes keep the invariant priors; the GP does not disturb them.
    priors = {p.name: p.prior for p in model._parameters}
    assert isinstance(priors["Fs_I"], moasarc.dist.LogFlat)
    assert isinstance(priors["k_I"], moasarc.dist.LogFlat)

    try:
        target = model.compile()
    except ModuleNotFoundError as error:
        pytest.skip(str(error))
    check = target.check_gradients()
    assert check.finite


def test_gp_common_latent_jacobian_matches_a_direct_reference():
    model = _joint_gp_model(kernel="matern32", source_magnified=False)
    try:
        target = model.compile()
    except ModuleNotFoundError as error:
        pytest.skip(str(error))

    term = model._terms[-1].component
    values = target.decode(target.initial_position)

    # Rebuild the common-latent log density independently and confirm the
    # term reproduces it, including the -sum log D flux-space Jacobian.
    from tinygp import GaussianProcess, solvers
    from tinygp.kernels import quasisep as q

    residuals, whites, times, logdet = [], [], [], 0.0
    for curve_term in term._terms:
        prediction, observed, error = term._mean_model._prediction(curve_term, values)
        loading = np.asarray(prediction.source_flux) * np.ones_like(np.asarray(observed))
        residuals.append((np.asarray(observed) - np.asarray(prediction.flux)) / loading)
        whites.append(np.asarray(error) / loading)
        times.append(np.asarray(curve_term.data.time))
        logdet += np.sum(np.log(np.abs(loading)))
    order = np.argsort(np.concatenate(times), kind="stable")
    all_t = np.concatenate(times)[order]
    all_r = np.concatenate(residuals)[order]
    all_w = np.concatenate(whites)[order]
    gp = GaussianProcess(
        q.Matern32(
            scale=math.exp(float(values["gp_log_scale"])),
            sigma=math.exp(float(values["gp_log_amp"])),
        ),
        all_t,
        diag=all_w**2,
        solver=solvers.QuasisepSolver,
        mean=0.0,
        assume_sorted=True,
    )
    expected = float(gp.log_probability(all_r)) - logdet
    assert float(term.log_density(values)) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("kernel", ["matern32", "matern52", "exp", "sho"])
def test_gp_log_density_is_finite_and_differentiable_across_the_prior(kernel):
    model = _joint_gp_model(kernel=kernel)
    try:
        target = model.compile()
    except ModuleNotFoundError as error:
        pytest.skip(str(error))
    rng = np.random.default_rng(3)
    base = np.asarray(target.initial_position, dtype=float)
    # Perturbations on the scale a warmed-up NUTS trajectory actually explores.
    # Far outside that the compiled target legitimately returns -inf (it maps
    # non-finite regions to -jnp.inf on purpose), so that is not a bug to test.
    finite_seen = 0
    for _ in range(6):
        position = base + rng.normal(0.0, 0.3, base.shape)
        value, gradient = target.value_and_grad(position)
        if not np.isfinite(float(value)):
            continue
        finite_seen += 1
        assert np.all(np.isfinite(np.asarray(gradient)))
    assert finite_seen >= 4


def test_integer_hmc_configuration_is_validated_before_numpyro():
    with pytest.raises(ValueError, match="max_tree_depth must be an integer"):
        moasarc.hmc.NUTSConfig(max_tree_depth=10.5)
    with pytest.raises(ValueError, match="conditional_harmonics"):
        moasarc.ParameterizationConfig(conditional_harmonics=3.5)


def test_mb21333_galactic_tangent_basis_matches_handoff():
    basis = galactic_tangent_basis(267.060166666667, -34.1242666666667)
    expected = np.asarray([
        [0.8576734859695686, 0.5141947019027027],
        [0.5141947019027027, -0.8576734859695673],
    ])
    # The handoff coefficients were generated by the full astronomy stack;
    # moasarc's dependency-free IAU rotation agrees to better than 2e-8.
    np.testing.assert_allclose(basis, expected, rtol=0.0, atol=2e-8)


def test_conditional_parallax_chart_roundtrips_and_has_finite_gradient():
    rng = np.random.default_rng(4)
    phi = rng.uniform(0.0, 2.0 * np.pi, 600)
    log_radius = -2.0 + 0.25 * np.cos(phi) + rng.normal(0.0, 0.12, phi.size)
    radius = np.exp(log_radius)
    basis = galactic_tangent_basis(267.060166666667, -34.1242666666667)
    lb = np.column_stack((radius * np.cos(phi), radius * np.sin(phi)))
    ne = lb @ basis
    fitted = fit_conditional_parallax(
        ne[:, 0], ne[:, 1], basis_lb_from_ne=basis, harmonics=3
    )

    event = moasarc.Event(
        "MB21333",
        sky=moasarc.SkyCoord(267.060166666667, -34.1242666666667),
    )
    model = moasarc.BayesModel(event=event)
    model.prior("piEN", moasarc.Normal(0.0, 1.0))
    model.prior("piEE", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def ring(piEN, piEE):
        return -0.5 * ((jnp.hypot(piEN, piEE) - 0.14) / 0.02) ** 2

    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(
            parallax="lb_conditional", conditional_harmonics=3
        ),
        conditional_parallax=fitted,
        initial_values={"piEN": ne[0, 0], "piEE": ne[0, 1]},
    )
    physical = {"piEN": ne[20, 0], "piEE": ne[20, 1]}
    position = target.encode(physical)
    decoded = target.decode(position)
    assert decoded["piEN"] == pytest.approx(physical["piEN"], rel=2e-5)
    assert decoded["piEE"] == pytest.approx(physical["piEE"], rel=2e-5)
    value, gradient = jax.value_and_grad(target.log_density)(position)
    assert np.isfinite(value)
    assert np.all(np.isfinite(gradient))


def _correlated_gaussian_target(whitening=None):
    # A strongly correlated Gaussian in coordinate space: without whitening the
    # Hessian of -log p is far from the identity.
    model = moasarc.BayesModel()
    model.prior("a", moasarc.Normal(0.0, 1.0))
    model.prior("b", moasarc.Normal(0.0, 1.0))
    model.prior("c", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(a, b, c):
        return (
            -20.0 * (a - b) ** 2
            - 8.0 * (b - c) ** 2
            - 0.5 * (a ** 2 + b ** 2 + c ** 2)
        )

    return model.compile(whitening=whitening)


def test_compute_fisher_transform_whitens_the_hessian():
    from moasarc.parameterization import compute_fisher_transform

    target = _correlated_gaussian_target()
    whitening = compute_fisher_transform(target, target.initial_position)
    whitened = _correlated_gaussian_target(whitening=whitening)

    hessian = jax.hessian(lambda z: -whitened.log_density(z))(
        jnp.asarray(whitened.initial_position)
    )
    hessian = np.asarray(hessian)
    assert np.allclose(hessian, np.eye(3), atol=1e-6)


def test_whitening_is_a_valid_reparameterization():
    from moasarc.parameterization import compute_fisher_transform

    target = _correlated_gaussian_target()
    centre, lower = compute_fisher_transform(target, target.initial_position)
    whitened = _correlated_gaussian_target(whitening=(centre, lower))

    constant = float(np.linalg.slogdet(lower)[1])
    rng = np.random.default_rng(0)
    for _ in range(4):
        w = rng.normal(size=3)
        z = centre + lower @ w
        assert float(whitened.log_density(w)) == pytest.approx(
            float(target.log_density(z)) + constant, rel=1e-6, abs=1e-6
        )
        # physical values round-trip through the whitened chart
        decoded = whitened.decode(w)
        assert decoded["a"] == pytest.approx(float(z[0]))


def test_nuts_fisher_pilot_produces_a_whitened_production_target():
    model = moasarc.BayesModel()
    model.prior("a", moasarc.Normal(0.0, 1.0))
    model.prior("b", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(a, b):
        return -30.0 * (a - b) ** 2 - 0.5 * (a ** 2 + b ** 2)

    result = model.nuts(
        num_warmup=20,
        num_samples=20,
        num_chains=1,
        pilot_warmup=40,
        pilot_samples=40,
        progress_bar=False,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    roles = [attempt.role for attempt in result.attempts]
    assert "fisher-pilot" in roles
    production = result.attempts[-1]
    assert production.role == "production"
    assert production.target.parameterization.whitening is not None
    assert result.divergences == 0


def test_numpyro_nuts_smoke():
    model = moasarc.BayesModel()
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    result = model.nuts(
        init_param={"x": 1.0},
        num_warmup=30,
        num_samples=40,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    assert result.samples["x"].shape == (1, 40)
    assert result.attempts[-1].target.decode(
        result.attempts[-1].target.initial_position
    )["x"] == pytest.approx(1.0)
    assert abs(float(np.mean(result.samples["x"])) - 1.5) < 0.25
    assert result.divergences == 0


def _te_hub_model(*, q_prior, rho_prior, u0_prior=None):
    model = moasarc.BayesModel()
    model.prior("tE", moasarc.LogUniform(1.0, 100.0))
    model.prior("u0", u0_prior or moasarc.Normal(0.0, 0.5))
    model.prior("rho", rho_prior)
    model.prior("q", q_prior)

    @model.likelihood
    def likelihood(tE, u0, rho, q):
        return -0.5 * (tE - 20.0) ** 2 - 0.5 * (u0 / 0.1) ** 2 - jnp.log(rho) - jnp.log(q)

    return model


def test_te_hub_activates_and_couples_te_with_all_companions():
    model = _te_hub_model(
        q_prior=moasarc.Uniform(0.0, 1.0),
        rho_prior=moasarc.LogUniform(1e-4, 1e-1),
    )
    target = model.compile(
        initial_values={"tE": 20.0, "u0": 0.05, "rho": 0.01, "q": 0.3}
    )
    blocks = [block for block in target.parameterization.blocks if isinstance(block, _TEHubBlock)]
    assert len(blocks) == 1
    hub = blocks[0]
    assert hub.names == ("tE", "u0", "rho", "q")
    modes = {entry["name"]: entry["mode"] for entry in hub.metadata()["companions"]}
    # u0 is signed/Normal -> couples linearly; rho is LogUniform (bounded, log
    # domain) -> log_bounded; q is Uniform (bounded, linear domain) ->
    # linear_bounded.  All three distinct "no hard cut" families exercised at
    # once.
    assert modes == {"u0": "linear", "rho": "log_bounded", "q": "linear_bounded"}


def test_te_hub_jacobian_is_exact_across_mixed_companion_modes():
    model = _te_hub_model(
        q_prior=moasarc.Uniform(0.0, 1.0),
        rho_prior=moasarc.LogUniform(1e-4, 1e-1),
    )
    target = model.compile(
        initial_values={"tE": 20.0, "u0": 0.05, "rho": 0.01, "q": 0.3}
    )
    sampled_names = ("tE", "u0", "rho", "q")

    def decode_all(z):
        values, _logdet = target.parameterization.decode(z)
        return jnp.stack(tuple(jnp.asarray(values[name]) for name in sampled_names))

    rng = np.random.default_rng(1)
    for _ in range(5):
        position = jnp.asarray(target.initial_position) + jnp.asarray(
            rng.normal(scale=0.4, size=target.dimension)
        )
        _values, logdet = target.parameterization.decode(position)
        jacobian = jax.jacrev(decode_all)(position)
        assert float(logdet) == pytest.approx(
            float(jnp.linalg.slogdet(jacobian)[1]), rel=1e-6
        )


def test_te_hub_bounded_companions_never_leave_their_declared_box():
    model = _te_hub_model(
        q_prior=moasarc.Uniform(0.0, 1.0),
        rho_prior=moasarc.LogUniform(1e-4, 1e-1),
    )
    target = model.compile(
        initial_values={"tE": 20.0, "u0": 0.05, "rho": 0.01, "q": 0.3}
    )
    # Sweep tE and the companion coordinates over a wide range: q must stay in
    # (0, 1) and rho in (1e-4, 1e-1) with no discontinuity ("hard cut") as tE
    # moves the coupling shears the pre-sigmoid argument, it never breaches the
    # user's declared interval.
    for z_hub in np.linspace(-3.0, 3.0, 7):
        for z_q in np.linspace(-8.0, 8.0, 5):
            for z_rho in np.linspace(-8.0, 8.0, 5):
                position = jnp.asarray([z_hub, 0.0, z_rho, z_q])
                values, _logdet = target.parameterization.decode(position)
                assert 0.0 < float(values["q"]) < 1.0
                assert 1e-4 < float(values["rho"]) < 1e-1
                assert np.isfinite(float(values["tE"]))


def test_te_hub_encode_decode_roundtrip():
    model = _te_hub_model(
        q_prior=moasarc.LogFlat(),
        rho_prior=moasarc.LogFlat(),
    )
    target = model.compile(
        initial_values={"tE": 20.0, "u0": 0.05, "rho": 0.01, "q": 0.3}
    )
    physical = {"tE": 35.0, "u0": -0.2, "rho": 0.02, "q": 0.15}
    position = target.encode(physical)
    decoded = target.decode(position)
    for name, value in physical.items():
        assert decoded[name] == pytest.approx(value, rel=1e-6)
    assert target.check_gradients(position).finite


def test_te_hub_preserves_the_declared_prior_exactly():
    # The hub only changes the sampler coordinate; the physical parameter's
    # log-prior density (and hence the target log-density at any physical
    # point) must be identical to what a direct, un-hub-coupled evaluation of
    # the same priors and likelihood would give.
    model = _te_hub_model(
        q_prior=moasarc.LogFlat(),
        rho_prior=moasarc.LogFlat(),
    )
    target = model.compile(
        initial_values={"tE": 20.0, "u0": 0.05, "rho": 0.01, "q": 0.3}
    )
    physical = {"tE": 22.0, "u0": -0.03, "rho": 0.008, "q": 0.25}
    position = target.encode(physical)
    log_density = float(target.log_density(position))

    priors = {parameter.name: parameter.prior for parameter in model._parameters}
    expected_prior_mass = sum(
        float(priors[name].jax_log_prob(value)) for name, value in physical.items()
    )
    _values, logdet = target.parameterization.decode(jnp.asarray(position))
    expected_likelihood = float(
        -0.5 * (physical["tE"] - 20.0) ** 2
        - 0.5 * (physical["u0"] / 0.1) ** 2
        - math.log(physical["rho"])
        - math.log(physical["q"])
    )
    assert log_density == pytest.approx(
        expected_prior_mass + expected_likelihood + float(logdet), rel=1e-6
    )


def test_te_hub_galactic_prior_forces_log_pairing_for_rho_and_q_only():
    model = moasarc.BayesModel()
    model.prior("tE", moasarc.LogUniform(1.0, 100.0))
    model.prior("u0", moasarc.Normal(0.0, 0.5))
    model.prior("rho", moasarc.Flat())
    model.prior("q", moasarc.Flat())
    initial = {"tE": 20.0, "u0": 0.05, "rho": 0.01, "q": 0.3}

    plan = build_parameterization(
        model._parameters,
        config=moasarc.ParameterizationConfig(),
        initial_values=initial,
        has_galactic_prior=True,
    )
    hub = next(block for block in plan.blocks if isinstance(block, _TEHubBlock))
    modes = {entry["name"]: entry["mode"] for entry in hub.metadata()["companions"]}
    # GAPMOE forces log-pairing for the positive-domain companions (rho, q)
    # even though they were declared Flat, but never for u0 (signed).
    assert modes == {"u0": "linear", "rho": "log", "q": "log"}

    plan_no_gapmoe = build_parameterization(
        model._parameters,
        config=moasarc.ParameterizationConfig(),
        initial_values=initial,
        has_galactic_prior=False,
    )
    hub_no_gapmoe = next(
        block for block in plan_no_gapmoe.blocks if isinstance(block, _TEHubBlock)
    )
    modes_no_gapmoe = {
        entry["name"]: entry["mode"] for entry in hub_no_gapmoe.metadata()["companions"]
    }
    assert modes_no_gapmoe == {"u0": "linear", "rho": "linear", "q": "linear"}
