import numpy as np
import pytest

import moasarc as m


def test_local_geometry_uses_correlated_likelihood_and_preserves_posterior():
    import jax.numpy as jnp

    model = m.BayesModel(microlensing=m.MicrolensModel())
    model.prior("x", m.Flat())
    model.prior("y", m.Flat())
    cov = np.array([[0.16, 0.14], [0.14, 0.25]])
    precision = jnp.asarray(np.linalg.inv(cov))

    @model.likelihood
    def correlated(x, y):
        residual = jnp.stack([x - 1.5, y + 0.3])
        return -0.5 * residual @ precision @ residual

    result = model.inference.nuts(
        init_param={"x": 1.0, "y": 0.0}, initialization="local", num_warmup=80,
        num_samples=200, num_chains=2, progress_bar=False, max_retries=0,
    )
    metric = result.adaptation["initial_metric"]["inverse_mass_matrix"]
    np.testing.assert_allclose(metric, cov, rtol=1e-6)
    np.testing.assert_allclose(result.sampler_positions.mean(axis=(0, 1)), [1.5, -0.3], atol=0.09)
    assert result.diagnostics["initialization"]["prepared_log_density"] > -1e-8
    assert result.adaptation["inverse_mass_matrix"].shape == (2, 2, 2)


@pytest.mark.parametrize("signed", [True, False])
def test_event_start_profiles_live_noise_with_full_lcbinint_target(signed):
    t = np.linspace(-2, 2, 72)
    sigma = np.geomspace(0.008, 0.08, len(t))
    lens = dict(t0=0., tE=1., u0=0.5, alpha=0.3, q=0.1, s=1.2, rho=0.005)
    geometry = m.MicrolensModel()
    template = m.LightCurveData(t, np.ones_like(t), sigma, name="I")
    curve = geometry.curves(template, engine=m.Engine("lcbinint"))[0].curve
    mag = np.asarray(curve.magnification(t, lens))
    flux = 1.5 * mag + 0.2 + np.random.default_rng(71).normal(
        scale=np.sqrt(sigma**2 + 0.045**2)
    )
    data = m.LightCurveData(t, flux, sigma, name="I")
    model = m.BayesModel(data=data, microlensing=geometry)
    for key, value in lens.items():
        if key == "t0":
            model.prior(key, m.Normal(0., 0.01))
        else:
            model.fixed(key, value)
    model.photometry(reference="I", noise="absolute_ratio")
    model.prior("Fs_I", m.LogNormal(1.5, 0.3))
    model.prior("Fb_I", m.Normal(0., 0.5))
    model.prior("error_scale_I", m.LogFlat())
    model.prior("error_floor_ratio_I", m.Cauchy(0., 1.) if signed else m.HalfCauchy(1.))
    model.likelihood("gaussian")
    result = model.inference.nuts(
        init_param={"t0": 0.001}, num_warmup=12, num_samples=8,
        num_chains=2, dense_mass=False, progress_bar=False, max_retries=0,
    )
    report = result.diagnostics["initialization"]
    assert report["engines"]["I"]["engine"] == "lcbinint"
    assert report["metric_method"] == "photometric_fisher_with_remaining_curvature"
    assert result.diagnostics["potential_evaluation"] == "inline"
    block = report["bands"]["I"]["profile_covariance"]
    assert block.shape == (2, 2) and np.linalg.eigvalsh(block).min() > 0
    assert report["prepared_log_density"] >= report["initial_log_density"]
    assert np.isfinite(result.sampler_positions).all()
    assert (result.samples["Fs_I"] > 0).all()
    assert result.adaptation["inverse_mass_matrix"].shape == (2, 5, 5)
    if signed:
        cadence = model.prepare_cadence(initial_values={"t0": 0.001}, initialization="local")
        assert cadence.preconditioner is not None
        draws = cadence.sample(warmup=4, draws=4, seed=8, max_tree_depth=3)
        np.testing.assert_allclose(
            draws["exact_logp"], [cadence.full.log_density(z) for z in draws["position"]]
        )


def test_profile_width_agrees_with_independent_marginalization():
    # With fixed fluxes and p(A) proportional to 1/A, A squared has a
    # conditional inverse-gamma distribution. Integrate out A analytically.
    from scipy.integrate import cumulative_trapezoid
    from moasarc._initial_geometry import _noise_profile
    from moasarc.parameterization import _LogBlock

    rng = np.random.default_rng(12)
    mag = np.linspace(1, 2, 99)
    quoted = np.geomspace(0.04, 0.20, mag.size)
    y = 2 * mag + rng.normal(scale=np.hypot(quoted, 0.09))
    data = m.LightCurveData(np.arange(mag.size), y, quoted, name="I")
    scale, ratio = "error_scale_I", "error_floor_ratio_I"
    priors = {scale: m.LogFlat(), ratio: m.HalfCauchy(1.)}
    _, covariance = _noise_profile(
        data, mag, dict(Fs_I=2., Fb_I=0., error_floor_ratio_I=0.3),
        priors, [_LogBlock(scale), _LogBlock(ratio)],
    )
    log_r = np.linspace(-14., 9., 4001)
    variance = data.normalized_flux_err**2 + np.exp(2 * log_r[:, None])
    rss = np.sum((y - 2 * mag)**2 / variance, axis=1)
    density = (log_r - np.log1p(np.exp(2 * log_r))
               - 0.5 * np.log(variance).sum(axis=1) - 0.5 * len(y) * np.log(rss))
    cdf = cumulative_trapezoid(np.exp(density - density.max()), log_r, initial=0)
    low, high = np.interp([0.16, 0.84], cdf / cdf[-1], log_r)
    assert np.sqrt(covariance[1, 1]) == pytest.approx((high - low) / 2, rel=0.12)



def test_pilot_geometry_transports_and_only_widens_repeated_spread():
    from moasarc._initial_geometry import widen_from_pilot

    model = m.BayesModel(microlensing=m.MicrolensModel())
    model.prior("x", m.Normal(10.0, 2.0))
    model.prior("y", m.Normal(0.0, 1.0))
    target = model.compile()
    x = np.tile([6., 14., 6., 14.], 8)
    metric, report = widen_from_pilot(target, np.eye(2), {"x": x, "y": 0*x})
    assert report["widened_directions"] == 1
    np.testing.assert_allclose(metric, np.diag([np.var((x[:16] - 10) / 2, ddof=1), 1.]))
    x[16:] = 10.
    metric, _ = widen_from_pilot(target, np.eye(2), {"x": x, "y": 0*x})
    np.testing.assert_allclose(metric, np.eye(2))


@pytest.fixture
def short_photometry():
    time = np.linspace(-1., 1., 20)
    error = np.linspace(0.04, 0.10, time.size)
    lens = dict(t0=0., tE=1., u0=0.5, alpha=0.3, q=0.1, s=1.2, rho=0.005)
    geometry = m.MicrolensModel()
    template = m.LightCurveData(time, np.ones_like(time), error, name="I")
    curve = geometry.curves(template, engine=m.Engine("lcbinint"))[0].curve
    mag = np.asarray(curve.magnification(time, lens))
    data = m.LightCurveData(time, 1.4 * mag + 0.2 + error * np.sin(10 * time), error, name="I")
    return data, geometry, lens


@pytest.mark.parametrize("sample_error", [False, True])
def test_initial_information_matches_gaussian_moments(short_photometry, sample_error):
    import jax
    import jax.numpy as jnp
    from moasarc._initial_geometry import _estimate_initial_covariance

    data, geometry, lens = short_photometry
    model = m.BayesModel(data=data, engine="lcbinint", microlensing=geometry)
    for name, value in lens.items():
        model.fixed(name, value)
    model.photometry(reference="I")
    model.prior("Fs_I", m.LogNormal(1.4, 0.3))
    model.prior("Fb_I", m.Normal(0.2, 0.5))
    if sample_error:
        model.prior("log_k_I", m.Normal(0.1, 0.2))
    else:
        model.fixed("log_k_I", 0.1)

    @model.factor
    def blend_calibration(Fb_I):
        return -0.5 * ((Fb_I - 0.21) / 0.3)**2

    model.likelihood("gaussian")
    initial = {"Fs_I": 1.4, "Fb_I": 0.1}
    target = model.compile(initial_values=initial)
    point = target.initial_position
    estimate, fallback = _estimate_initial_covariance(target, point)
    assert fallback is None

    def fluxes_and_log_scale(z):
        values = target.decode(z)
        return jnp.stack((values["Fs_I"], values["Fb_I"], values["log_k_I"]))

    source, blend, log_scale_gradient = np.asarray(jax.jacfwd(fluxes_and_log_scale)(point))
    curve = geometry.curves(data, engine=m.Engine("lcbinint"))[0].curve
    magnification = np.asarray(curve.magnification(data.time, lens))
    error = data.effective_flux_err * np.exp(float(target.decode(point)["log_k_I"]))
    weighted = (magnification[:, None] * source + blend) / error[:, None]
    photometric = weighted.T @ weighted
    photometric += 2 * len(data) * np.outer(log_scale_gradient, log_scale_gradient)
    remaining = target.build_group_potential(lambda label: label != "light_curve_likelihood")
    np.testing.assert_allclose(
        estimate.observed_information, photometric + jax.hessian(remaining)(point),
        rtol=1e-8, atol=1e-8,
    )

    result = model.nuts(init_param=initial, num_warmup=8, num_samples=4,
                        num_chains=1, max_tree_depth=3, cadence="off",
                        potential_evaluation="inline", progress_bar=False, output_dir=None)
    assert result.diagnostics["initialization"]["metric_method"] == estimate.method
    assert np.isfinite(result.sampler_positions).all()


@pytest.mark.parametrize("likelihood", ["profile", "marginal"])
def test_auto_uses_observed_curvature_for_eliminated_flux(short_photometry, likelihood):
    data, geometry, lens = short_photometry
    model = m.BayesModel(data=data, engine="lcbinint", microlensing=geometry)
    model.prior("t0", m.Normal(0., 0.04))
    for name, value in lens.items():
        if name != "t0":
            model.fixed(name, value)
    if likelihood == "marginal":
        model.photometry(reference="I", noise="marginal")
    model.likelihood(likelihood)
    result = model.nuts(init_param={"t0": 0.01}, num_warmup=8, num_samples=4,
                        num_chains=1, max_tree_depth=3, cadence="off",
                        potential_evaluation="inline", progress_bar=False, output_dir=None)
    assert result.diagnostics["initialization"]["metric_method"] == "finite_difference_gradient_hessian"
    assert np.isfinite(result.sampler_positions).all()


@pytest.fixture
def joint_model(short_photometry):
    data, geometry, lens = short_photometry
    return m.Model(
        m.System(geometry),
        m.Photometry(m.Event("joint").add(data), flux="joint", reference="I",
                     source=m.LogNormal(1.4, 0.3), blend=m.Normal(0.2, 0.5)),
        fixed=lens,
    )


@pytest.mark.parametrize("shared", [False, True])
def test_joint_model_nuts_uses_photometric_fisher_at_physical_start(joint_model, shared):
    model = joint_model
    start = {"Fs_I": 1.4, "Fb_I": 0.2}
    target = model.compile({"Fs_I": 1.1, "Fb_I": 0.4}) if shared else None
    result = model.nuts(start, target=target, num_warmup=8, num_samples=4,
                        num_chains=1, max_tree_depth=3, cadence="off",
                        progress_bar=False, output_dir=None)
    info = result.diagnostics["initialization"]
    assert info["metric_method"] == "photometric_fisher_with_remaining_curvature"
    if shared:
        assert info["initial_log_density"] == pytest.approx(float(target.log_density(target.encode(start))))
    assert np.isfinite(result.sampler_positions).all()


def test_shared_photometric_start_respects_manual_geometry(short_photometry, monkeypatch):
    from moasarc.hmc import NUTS, NUTSConfig

    data, geometry, lens = short_photometry
    fixed = {name: value for name, value in lens.items() if name != "t0"}
    model = m.Model(m.System(geometry), m.Photometry(m.Event("profile").add(data)),
                    fixed=fixed, priors={"t0": m.Normal(0., 0.04)})
    target = model.compile({"t0": 0.})
    start = {"t0": 0.01}
    monkeypatch.setattr(NUTS, "run", lambda self: self.config)
    config = model.nuts(start, target=target, config=NUTSConfig())
    assert config.initialization == "local"
    np.testing.assert_array_equal(config.init_positions, target.encode(start))
    assert model.nuts(start, target=target, initialization="manual").initialization == "manual"
    metric = np.eye(1)
    config = model.nuts(start, target=target, inverse_mass_matrix=metric)
    np.testing.assert_array_equal(config.inverse_mass_matrix, metric)
    assert config.initialization == "auto"
    with pytest.raises(TypeError, match="initial position"):
        model.nuts(start, target=target, init_positions=np.zeros(1))


def test_joint_fisher_includes_lens_and_external_observation(short_photometry):
    """Compare the combined information to an independent flux difference in the chart."""
    import jax
    from moasarc._initial_geometry import _estimate_initial_covariance

    data, geometry, lens = short_photometry
    model = m.Model(
        m.System(geometry),
        m.Photometry(m.Event("joint").add(data), flux="joint", reference="I",
                     source=m.LogNormal(1.4, 0.3), blend=m.Normal(0.2, 0.5)),
        m.Observation("calibration", ("Fs_I", "Fb_I"), lambda fs, fb: -0.5 * ((fs + fb - 1.6) / 0.1)**2),
        fixed={k: v for k, v in lens.items() if k != "t0"},
        priors={"t0": m.Uniform(-0.2, 0.2)},
    )
    target = model.compile({"t0": 0.01, "Fs_I": 1.4, "Fb_I": 0.2})
    z = target.initial_position
    estimate, reason = _estimate_initial_covariance(target, z)
    assert reason is None
    assert estimate.method == "photometric_fisher_with_remaining_curvature"

    def flux(point):
        return np.asarray(model.predict(target.decode(point))["I"].flux)

    step = 1e-5
    jacobian = np.column_stack([
        (flux(z + d) - flux(z - d)) / (2 * step) for d in step * np.eye(target.dimension)
    ])
    weighted = jacobian / data.effective_flux_err[:, None]
    remaining = target.build_group_potential(lambda label: label != "light_curve_likelihood")
    expected = weighted.T @ weighted + jax.hessian(remaining)(z)
    np.testing.assert_allclose(estimate.observed_information, expected, rtol=1e-5, atol=1e-6)


def test_unsupported_jvp_falls_back_to_observed_metric(joint_model, monkeypatch):
    from moasarc import _initial_geometry as geometry

    target = joint_model.compile({"Fs_I": 1.4, "Fb_I": 0.2})

    def unsupported(*args):
        raise NotImplementedError("test backend does not support JVP")

    monkeypatch.setattr(geometry, "_gaussian_photometric_information", unsupported)
    _, metric, report = geometry.prepare_geometry(target, target.initial_position)
    assert report["metric_method"] == "finite_difference_gradient_hessian"
    assert report["photometric_fisher_fallback"] == "test backend does not support JVP"
    assert np.linalg.eigvalsh(metric).min() > 0
