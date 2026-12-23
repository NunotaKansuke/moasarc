import numpy as np
import pytest

import jax
import jax.numpy as jnp

import moasarc


PARAMETERS = {
    "t0": 0.0, "tE": 1.0, "u0": 0.2, "alpha": 0.3,
    "s": 1.2, "q": 0.1, "rho": 0.01,
}


def _declare_m1_photometry(model):
    """Explicit proper synthetic priors required by E06 joint photometry."""
    for dataset in model.dataset_names:
        model.prior(f"Fs_{dataset}", moasarc.LogNormal(1.0, 1.0))
        model.prior(f"Fb_{dataset}", moasarc.Normal(0.0, 5.0))
        model.fixed(f"log_k_{dataset}", 0.0)


def test_auto_engine_selects_the_base_install_backend():
    assert moasarc.Engine().resolve() == "lcbinint"
    assert moasarc.Engine().resolve(moasarc.LimbDarkening.linear(0.4)) == "lcbinint"
    assert moasarc.Engine("lcbinint").resolve() == "lcbinint"
    assert moasarc.Engine("autodiff-vbm").name == "vbm"
    assert moasarc.Engine("vbm").resolve(moasarc.LimbDarkening.linear(0.4)) == "vbm"
    with pytest.raises(ValueError, match="only linear limb darkening"):
        moasarc.Engine("vbm").resolve(moasarc.LimbDarkening.square_root(0.2, 0.1))


def test_microlensing_model_collects_all_effect_configuration():
    data = moasarc.LightCurveData(
        np.linspace(-0.1, 0.1, 3), np.ones(3), np.ones(3), name="I"
    )
    microlensing = moasarc.MicrolensModel(
        lens="binary",
        source="single",
        parallax=True,
        terrestrial=True,
        orbital_motion="circular",
        xallarap="circular_elements",
        t_ref=0.0,
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=microlensing
    )
    assert model.microlensing is microlensing
    declaration = moasarc.Model(moasarc.System(microlensing))
    assert declaration.system.lens is microlensing
    assert moasarc.Model is not moasarc.MicrolensModel
    with pytest.raises(ValueError, match="Event.sky"):
        model.predict(PARAMETERS)


def _real_magnification(engine, times, parameters, **kwargs):
    try:
        return moasarc.magnification(
            times, parameters, engine=engine,
            numerics=moasarc.Numerics(tol=1.0e-4, reltol=1.0e-4),
            **kwargs,
        )
    except ModuleNotFoundError as error:
        pytest.skip(str(error))


def test_real_engines_share_physical_convention_and_have_gradients():
    times = jnp.linspace(-0.12, 0.12, 5)
    vbm = _real_magnification("vbm", times, PARAMETERS)
    lcbinint = _real_magnification("lcbinint", times, PARAMETERS)
    np.testing.assert_allclose(vbm, lcbinint, rtol=3.0e-5, atol=8.0e-5)

    for engine in ("vbm", "lcbinint"):
        gradient = jax.grad(
            lambda t0: jnp.sum(
                _real_magnification(engine, times, {**PARAMETERS, "t0": t0})
            )
        )(PARAMETERS["t0"])
        assert jnp.isfinite(gradient)


def test_joint_gaussian_selects_engines_and_uses_reference_flux_ratios():
    times = np.linspace(-0.12, 0.12, 4)
    uniform = moasarc.LightCurveData(
        times, np.ones(4), np.full(4, 0.03), name="I"
    )
    darkened = moasarc.LightCurveData(
        times, np.ones(4), np.full(4, 0.03), name="V",
        limb_darkening=moasarc.LimbDarkening.linear(0.4),
    )
    event = moasarc.Event("mixed").add(uniform).add(darkened)
    try:
        model = moasarc.BayesModel(
            event=event, engine="auto", microlensing=moasarc.MicrolensModel()
        )
        model.prior("t0", moasarc.Normal(0.0, 0.1))
        for name, value in PARAMETERS.items():
            if name != "t0":
                model.fixed(name, value)
        model.photometry(reference="I")
        _declare_m1_photometry(model)
        component = model.likelihood("gaussian")
    except ModuleNotFoundError as error:
        pytest.skip(str(error))

    assert component.selected_engines == {"I": "lcbinint", "V": "lcbinint"}
    assert {"Fs_I", "Fb_I", "Fs_V", "Fb_V"}.issubset(model.param_names)
    target = model.compile()
    assert "z_log_Fs_I" in target.coordinate_names
    assert "z_log_ratio_Fs_V_to_Fs_I" in target.coordinate_names
    position = target.encode({"Fs_I": 2.0, "Fs_V": 3.0})
    decoded = target.decode(position)
    assert decoded["Fs_I"] == pytest.approx(2.0)
    assert decoded["Fs_V"] == pytest.approx(3.0)
    assert target.metadata()["terms"] == ["light_curve_likelihood"]
    assert target.check_gradients().finite


@pytest.mark.vbm
def test_baseline_source_flux_chart_samples_fbase_and_returns_physical_fb():
    times = np.linspace(-0.2, 0.2, 7)
    data = moasarc.LightCurveData(
        times,
        np.full(times.size, 1.0),
        np.full(times.size, 0.03),
        name="I",
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.photometry(reference="I")
    _declare_m1_photometry(model)
    component = model.likelihood("gaussian")
    target = model.compile(
        initial_values={"Fs_I": 2.3, "Fb_I": -0.4},
        jit=False,
    )

    assert "z_Fbase_I" in target.coordinate_names
    assert "z_Fb_I" not in target.coordinate_names
    assert component.diagnostics()["flux_parameterization"] == "baseline_source"
    assert target.metadata()["parameterization"]["blocks"][-1]["kind"] == "source_baseline"

    position = target.encode({"Fs_I": 2.3, "Fb_I": -0.4})
    decoded = target.decode(position)
    assert decoded["Fs_I"] == pytest.approx(2.3)
    assert decoded["Fb_I"] == pytest.approx(-0.4)

    prediction = component.predictions(decoded)["I"]
    np.testing.assert_allclose(
        prediction.flux,
        2.3 * np.asarray(prediction.magnification) - 0.4,
    )
    assert target.check_gradients(position).finite

    direct_model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    for name, value in PARAMETERS.items():
        direct_model.fixed(name, value)
    direct_model.photometry(reference="I", flux_parameterization="independent")
    _declare_m1_photometry(direct_model)
    direct_model.likelihood("gaussian")
    direct_target = direct_model.compile(
        initial_values={"Fs_I": 2.3, "Fb_I": -0.4},
        jit=False,
    )
    direct_position = direct_target.encode({"Fs_I": 2.3, "Fb_I": -0.4})
    assert float(target.log_density(position)) == pytest.approx(
        float(direct_target.log_density(direct_position)),
        rel=1.0e-10,
        abs=1.0e-10,
    )


def test_joint_gaussian_refuses_implicit_flux_and_error_priors():
    data = moasarc.LightCurveData(
        np.linspace(-0.1, 0.1, 4), np.ones(4), np.full(4, 0.03), name="I"
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    model.photometry(reference="I")
    with pytest.raises(ValueError, match=r"Fs_I, Fb_I, log_k_I"):
        model.likelihood("gaussian")

    assert not hasattr(moasarc, "PhotometricNoise")
    assert not hasattr(moasarc, "SourcePhotometry")


@pytest.mark.vbm
def test_absolute_ratio_noise_uses_dataset_scale_and_floor_ratio():
    errors = np.asarray([0.5, 1.0, 2.0, 4.0])
    data = moasarc.LightCurveData(
        np.linspace(-0.1, 0.1, errors.size),
        np.ones(errors.size),
        errors,
        name="I",
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    model.photometry(reference="I", noise="absolute_ratio")
    model.fixed("Fs_I", 1.0)
    model.fixed("Fb_I", 0.0)
    model.fixed("error_scale_I", 3.0)
    model.fixed("error_floor_ratio_I", 0.25)
    component = model.likelihood("gaussian")

    absolute_scale = 3.0
    floor_ratio = 0.25
    values = {
        "error_scale_I": absolute_scale,
        "error_floor_ratio_I": floor_ratio,
    }
    expected = absolute_scale * np.sqrt(
        (errors / data.error_reference) ** 2 + floor_ratio**2
    )
    np.testing.assert_allclose(component.noise.error(data, values), expected)
    physical = component.noise.physical_parameters(data, values)
    assert float(physical["k"]) == pytest.approx(
        absolute_scale / data.error_reference
    )
    assert float(physical["floor"]) == pytest.approx(absolute_scale * floor_ratio)
    decoded = component.noise_parameters(values)
    assert float(decoded["I"]["k"]) == pytest.approx(
        absolute_scale / data.error_reference
    )
    assert float(decoded["I"]["floor"]) == pytest.approx(
        absolute_scale * floor_ratio
    )
    assert component.required_parameters[-2:] == (
        "error_scale_I",
        "error_floor_ratio_I",
    )
    assert component.diagnostics()["noise"]["parameterization"] == "absolute_ratio"


def test_absolute_ratio_matches_direct_quadrature_over_random_inputs():
    """The normalized ratio chart is algebraically identical to K/sigma/S."""

    rng = np.random.default_rng(230598)
    for _ in range(32):
        sigma_star = np.exp(rng.uniform(-8.0, 8.0))
        quoted_sigma = np.exp(rng.uniform(-8.0, 8.0, size=17))
        absolute_scale = np.exp(rng.uniform(-8.0, 8.0))
        floor_ratio = np.exp(rng.uniform(-12.0, 4.0))

        chart_error = absolute_scale * np.sqrt(
            (quoted_sigma / sigma_star) ** 2 + floor_ratio**2
        )
        K = absolute_scale / sigma_star
        S = absolute_scale * floor_ratio
        direct_error = np.sqrt((K * quoted_sigma) ** 2 + S**2)
        np.testing.assert_allclose(chart_error, direct_error, rtol=5.0e-15, atol=1.0e-12)


def test_absolute_ratio_limit_at_zero_floor_ratio_is_multiplicative_scale():
    quoted_sigma = np.asarray([1.0e-8, 0.2, 1.0, 7.0, 1.0e8])
    sigma_star = 2.5
    absolute_scale = 3.75
    floor_ratio = 0.0
    expected = (absolute_scale / sigma_star) * quoted_sigma
    actual = absolute_scale * np.sqrt(
        (quoted_sigma / sigma_star) ** 2 + floor_ratio**2
    )
    np.testing.assert_allclose(actual, expected, rtol=5.0e-15, atol=5.0e-15)


@pytest.mark.vbm
def test_absolute_ratio_uses_raw_reference_and_ignores_legacy_emin():
    errors = np.asarray([0.4, 0.9, 2.0, 5.0])
    clean = moasarc.LightCurveData(
        np.arange(errors.size), np.ones(errors.size), errors, name="I"
    )
    legacy_metadata = moasarc.LightCurveData(
        np.arange(errors.size), np.ones(errors.size), errors,
        name="I_legacy", k=3.2, emin=17.0,
    )
    assert legacy_metadata.error_reference == pytest.approx(clean.error_reference)
    np.testing.assert_array_equal(
        legacy_metadata.normalized_flux_err, clean.normalized_flux_err
    )

    model = moasarc.BayesModel(
        data=legacy_metadata, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    model.photometry(reference="I_legacy", noise="absolute_ratio")
    model.fixed("Fs_I_legacy", 1.0)
    model.fixed("Fb_I_legacy", 0.0)
    model.fixed("error_scale_I_legacy", 2.3)
    model.fixed("error_floor_ratio_I_legacy", 0.4)
    component = model.likelihood("gaussian")
    values = {"error_scale_I_legacy": 2.3, "error_floor_ratio_I_legacy": 0.4}
    expected = 2.3 * np.sqrt(
        (errors / clean.error_reference) ** 2 + 0.4**2
    )
    np.testing.assert_allclose(component.noise.error(legacy_metadata, values), expected)


def test_absolute_ratio_noise_parameters_use_moasarc_positive_charts():
    times = np.linspace(-0.12, 0.12, 5)
    data = moasarc.LightCurveData(
        times,
        np.full(times.size, 1.2),
        np.linspace(0.02, 0.05, times.size),
        name="I",
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.photometry(reference="I", noise="absolute_ratio")
    model.prior("Fs_I", moasarc.LogNormal(1.0, 0.5))
    model.prior("Fb_I", moasarc.Normal(0.0, 1.0))
    model.prior("error_scale_I", moasarc.LogFlat())
    model.prior("error_floor_ratio_I", moasarc.HalfCauchy(0.3))
    target = model.compile(
        initial_values={
            "Fs_I": 1.2,
            "Fb_I": 0.0,
            "error_scale_I": data.error_reference,
            "error_floor_ratio_I": 0.05,
        },
        jit=False,
    )
    assert "z_log_error_scale_I" in target.coordinate_names
    assert "z_log_error_floor_ratio_I" in target.coordinate_names
    assert target.check_gradients().finite


def test_cauchy_prior_is_the_symmetric_extension_of_half_cauchy():
    from scipy.integrate import quad

    prior = moasarc.Cauchy(0.0, 0.3)
    half = moasarc.HalfCauchy(0.3)
    total, _ = quad(lambda x: np.exp(prior.log_prob(x)), -np.inf, np.inf)
    assert total == pytest.approx(1.0, rel=1e-8)
    for value in (1e-6, 0.1, 0.3, 4.0):
        assert prior.log_prob(value) == pytest.approx(half.log_prob(value) - np.log(2.0))
        assert prior.log_prob(-value) == pytest.approx(prior.log_prob(value))
        assert float(prior.jax_log_prob(value)) == pytest.approx(prior.log_prob(value))
    assert prior.optimizer_transform == "identity"


def test_absolute_ratio_floor_ratio_on_the_real_line_is_sign_symmetric():
    times = np.linspace(-0.12, 0.12, 5)
    data = moasarc.LightCurveData(
        times,
        np.full(times.size, 1.2),
        np.linspace(0.02, 0.05, times.size),
        name="I",
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.photometry(reference="I", noise="absolute_ratio")
    model.prior("Fs_I", moasarc.LogNormal(1.0, 0.5))
    model.prior("Fb_I", moasarc.Normal(0.0, 1.0))
    model.prior("error_scale_I", moasarc.LogFlat())
    model.prior("error_floor_ratio_I", moasarc.Cauchy(0.0, 0.3))
    initial = {
        "Fs_I": 1.2,
        "Fb_I": 0.0,
        "error_scale_I": data.error_reference,
        "error_floor_ratio_I": 0.05,
    }
    target = model.compile(initial_values=initial, jit=False)
    assert "z_error_floor_ratio_I" in target.coordinate_names
    index = list(target.coordinate_names).index("z_error_floor_ratio_I")
    z = np.asarray(target.encode(initial), dtype=float)
    flipped = z.copy()
    flipped[index] = -z[index]
    assert float(target.log_density(flipped)) == pytest.approx(
        float(target.log_density(z)), rel=1e-12
    )
    zero = z.copy()
    zero[index] = 0.0
    assert np.isfinite(float(target.log_density(zero)))
    assert target.check_gradients(zero).finite
    from moasarc.photometry import PhotometricNoiseConfig, _PhotometricNoise

    noise = _PhotometricNoise(PhotometricNoiseConfig("absolute_ratio"))
    values = {"error_scale_I": 2.0, "error_floor_ratio_I": -0.25}
    assert float(noise.physical_parameters(data, values)["floor"]) == pytest.approx(0.5)


def test_profile_likelihood_is_differentiable_without_flux_parameters():
    times = np.linspace(-0.12, 0.12, 5)
    magnification = np.asarray(_real_magnification("vbm", times, PARAMETERS))
    data = moasarc.LightCurveData(
        times, 1.7 * magnification + 0.2, np.full(times.size, 0.03), name="I"
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    model.prior("t0", moasarc.Normal(0.0, 0.1))
    for name, value in PARAMETERS.items():
        if name != "t0":
            model.fixed(name, value)
    component = model.likelihood("profile")
    assert component.required_flux_parameters == ()
    assert not any(name.startswith(("Fs_", "Fb_")) for name in model.param_names)
    assert model.compile().check_gradients().finite

    joint = moasarc.BayesModel(
        data=data,
        engine="vbm",
        numerics=moasarc.Numerics(tol=1.0e-4, reltol=1.0e-4),
        microlensing=moasarc.MicrolensModel(),
    )
    for name, value in PARAMETERS.items():
        joint.fixed(name, value)
    joint.photometry(reference="I")
    _declare_m1_photometry(joint)
    joint.likelihood("gaussian")
    target = joint.compile()
    initial = target.decode(target.initial_position)
    assert initial["Fs_I"] == pytest.approx(1.7, rel=1.0e-5)
    assert initial["Fb_I"] == pytest.approx(0.2, abs=1.0e-5)


def test_profile_flux_fit_is_finite_for_constant_magnification():
    source, blend = moasarc.LightCurveLikelihood._fitted_flux(
        jnp.ones(4), jnp.asarray([1.0, 2.0, 3.0, 4.0]), jnp.ones(4)
    )
    assert float(source) == pytest.approx(0.0)
    assert float(blend) == pytest.approx(2.5)


def test_initial_values_drive_the_joint_flux_fit_used_for_hmc_initialization():
    times = np.linspace(-0.2, 0.2, 9)
    fiducial = {**PARAMETERS, "t0": 0.07}
    magnification = np.asarray(_real_magnification("vbm", times, fiducial))
    data = moasarc.LightCurveData(
        times,
        2.3 * magnification - 0.4,
        np.linspace(0.02, 0.05, times.size),
        name="MOA_Red",
    )
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    model.prior("t0", moasarc.Normal(0.0, 0.2))
    for name, value in fiducial.items():
        if name != "t0":
            model.fixed(name, value)
    model.photometry(reference="MOA_Red")
    _declare_m1_photometry(model)
    model.likelihood("gaussian")

    target = model.compile(initial_values={"t0": fiducial["t0"]})
    initial = target.decode(target.initial_position)
    assert initial["t0"] == pytest.approx(fiducial["t0"])
    assert initial["Fs_MOA_Red"] == pytest.approx(2.3, rel=5e-4)
    assert initial["Fb_MOA_Red"] == pytest.approx(-0.4, abs=2e-3)


def test_old_flux_switch_is_removed_and_future_likelihoods_are_explicit():
    times = np.linspace(-0.1, 0.1, 3)
    data = moasarc.LightCurveData(times, np.ones(3), np.ones(3), name="I")
    model = moasarc.BayesModel(data=data, microlensing=moasarc.MicrolensModel())
    with pytest.raises(TypeError, match="flux= was removed"):
        model.likelihood("gaussian", flux="fit")
    with pytest.raises(TypeError, match="base= was removed"):
        model.likelihood("gaussian", base="I")
    with pytest.raises(NotImplementedError, match="student_t"):
        model.likelihood("student_t", nu=4.0)
    with pytest.raises(NotImplementedError, match="kernel='sho'"):
        model.likelihood("gp", kernel="sho")


@pytest.mark.vbm
def test_microlensing_predictions_are_available_without_a_bayesian_likelihood():
    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    values = dict(PARAMETERS)

    prediction = model.predict(values)["I"]
    assert prediction.flux is None
    np.testing.assert_allclose(
        prediction.magnification,
        moasarc.magnification(times, values, engine="vbm"),
    )
    assert model.engine_diagnostics()["engines"] == {"I": "vbm"}


@pytest.mark.vbm
def test_photometry_uses_explicit_fixed_error_scale_and_conditional_theta_star():
    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.photometry(reference="I")
    _declare_m1_photometry(model)

    @model.theta_star
    def theta_star(source_flux):
        return jnp.log(source_flux["I"]), 0.1

    model.likelihood("gaussian")
    target = model.compile()
    assert "log_k_I" not in target.physical_names
    values = target.decode(target.initial_position)
    assert "theta_star" in target.physical_names
    assert values["theta_star"] == pytest.approx(float(values["Fs_I"]))
    assert "theta_star_relation" in target.metadata()["terms"]
    assert target.check_gradients().finite


def test_theta_star_relation_is_explicit_and_surface_brightness_is_pure():
    times = np.linspace(-0.1, 0.1, 3)
    data = moasarc.LightCurveData(
        times, np.ones(3), np.ones(3), name="I"
    )
    model = moasarc.BayesModel(data=data, microlensing=moasarc.MicrolensModel())
    model.photometry(reference="I")
    with pytest.raises(TypeError, match="requires a relation"):
        model.theta_star()

    log_centre, log_sigma = moasarc.StellarModel.surface_brightness_relation(
        1.0, 15.0
    )
    assert np.isfinite(float(log_centre))
    assert float(log_sigma) == pytest.approx(0.051)


def test_stellar_model_builds_a_callable_with_user_calibration():
    theta_star = moasarc.StellarModel.surface_brightness(
        lambda source_flux: (
            source_flux["V"] - source_flux["I"] - 0.2,
            source_flux["I"] - 1.0,
        ),
        intrinsic_ln_scatter=0.08,
    )

    log_centre, log_sigma = theta_star({"V": 3.0, "I": 2.0})
    expected = moasarc.StellarModel.surface_brightness_relation(
        0.8,
        1.0,
        intrinsic_ln_scatter=0.08,
    )
    assert float(log_centre) == pytest.approx(float(expected[0]))
    assert float(log_sigma) == pytest.approx(0.08)
    assert theta_star.metadata()["kind"] == "surface_brightness"


def test_theta_star_log_coordinate_has_the_intended_normal_density():
    from moasarc.theta import _ThetaStarTerm

    centre = np.log(0.7)
    sigma = 0.2
    term = _ThetaStarTerm(
        lambda source_flux: (centre, sigma),
        name="theta_star",
        dataset_names=("I",),
    )
    at_centre = term.log_density({"theta_star": np.exp(centre), "Fs_I": 1.0})
    one_sigma = term.log_density(
        {"theta_star": np.exp(centre + sigma), "Fs_I": 1.0}
    )
    assert float(one_sigma - at_centre) == pytest.approx(-0.5)


@pytest.mark.vbm
def test_galactic_prior_activates_joint_physical_route():
    class GalacticPrior:
        names = ("DS",)

        def metadata(self):
            return {
                "mode": "conditional", "include_event_rate": True,
                "murel_interpolation": "none", "units": {"DS": "kpc"},
            }

        def log_density(self, values):
            return -0.5 * ((values["DS"] - 8.0) / 1.0) ** 2

    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    model = moasarc.BayesModel(
        data=data, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.prior("DS", moasarc.dist.Normal(8.0, 1.0))

    # The physical route can be declared before photometry and theta_star.
    model.galactic_prior(GalacticPrior())
    model.photometry(reference="I")
    _declare_m1_photometry(model)

    @model.theta_star
    def theta_star(source_flux):
        return jnp.log(source_flux["I"]), 0.1

    model.likelihood("gaussian")
    target = model.compile()
    assert target.metadata()["galactic_prior"] is True
    assert "galactic_prior" in target.metadata()["terms"]
    assert target.check_gradients().finite


def test_galactic_prior_requires_theta_star_and_joint_photometry():
    class GalacticPrior:
        names = ("DS",)

        def metadata(self):
            return {
                "mode": "conditional", "include_event_rate": True,
                "murel_interpolation": "none", "units": {"DS": "kpc"},
            }

        def log_density(self, values):
            return -0.5 * (values["DS"] - 8.0) ** 2

    times = np.linspace(-0.1, 0.1, 3)
    data = moasarc.LightCurveData(times, np.ones(3), np.ones(3), name="I")
    model = moasarc.BayesModel(data=data, microlensing=moasarc.MicrolensModel())
    model.prior("DS", moasarc.dist.Normal(8.0, 1.0))
    model.galactic_prior(GalacticPrior())
    model.photometry(reference="I")
    _declare_m1_photometry(model)
    model.likelihood("gaussian")
    with pytest.raises(ValueError, match="theta_star"):
        model.compile()


@pytest.mark.vbm
def test_isochrone_radius_compiles_with_joint_source_photometry():
    data = moasarc.LightCurveData(np.linspace(-0.1, 0.1, 4), np.ones(4),
                                  np.full(4, 0.03), name="I")
    model = moasarc.BayesModel(data=data, engine="vbm", microlensing=moasarc.MicrolensModel())
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.photometry(reference="I")
    _declare_m1_photometry(model)
    relation = moasarc.StellarModel.isochrone(
        lambda flux: jnp.array([20. - 2.5*jnp.log10(flux["I"])]),
        absolute_magnitudes=[[3.], [4.]], radius_rsun=[1., 2.],
        weights=[.4, .6], magnitude_covariance=[[.01]],
    )
    model.theta_star(relation)
    model.likelihood("gaussian")
    target = model.compile()
    values = target.decode(target.initial_position)
    start = relation.initial_log_radius({"I": values["Fs_I"]})
    assert np.log(values["theta_star"]) == pytest.approx(float(start))
    assert target.check_gradients().finite
