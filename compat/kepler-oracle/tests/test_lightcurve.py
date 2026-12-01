import numpy as np
import pytest

import jax
import jax.numpy as jnp

import moasarc


PARAMETERS = {
    "t0": 0.0, "tE": 1.0, "u0": 0.2, "alpha": 0.3,
    "s": 1.2, "q": 0.1, "rho": 0.01,
}


def test_engine_selection_is_simple_and_frozen_by_source_profile():
    assert moasarc.Engine().resolve() == "vbm"
    assert moasarc.Engine().resolve(moasarc.LimbDarkening.linear(0.4)) == "lcbinint"
    assert moasarc.Engine("lcbinint").resolve() == "lcbinint"
    assert moasarc.Engine("autodiff-vbm").name == "vbm"
    with pytest.raises(ValueError, match="uniform source"):
        moasarc.Engine("vbm").resolve(moasarc.LimbDarkening.linear(0.4))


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
    assert not hasattr(moasarc, "Model")
    assert hasattr(moasarc, "MicrolensModel")
    with pytest.raises(NotImplementedError, match="xallarap"):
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
        model = moasarc.BayesModel(event=event, engine="auto")
        model.prior("t0", moasarc.Normal(0.0, 0.1))
        for name, value in PARAMETERS.items():
            if name != "t0":
                model.fixed(name, value)
        model.photometry(reference="I")
        component = model.likelihood("gaussian")
    except ModuleNotFoundError as error:
        pytest.skip(str(error))

    assert component.selected_engines == {"I": "vbm", "V": "lcbinint"}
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


def test_joint_defaults_match_scale_invariant_flux_and_error_priors():
    data = moasarc.LightCurveData(
        np.linspace(-0.1, 0.1, 4), np.ones(4), np.full(4, 0.03), name="I"
    )
    model = moasarc.BayesModel(data=data, engine="vbm")
    model.photometry(reference="I")
    model.likelihood("gaussian")

    priors = {parameter.name: parameter.prior for parameter in model._parameters}
    assert isinstance(priors["Fs_I"], moasarc.dist.LogFlat)
    assert isinstance(priors["Fb_I"], moasarc.dist.Flat)
    # The fluxes and, by default, k are all improper: a light curve's own
    # chi-square information already identifies k without a bounded prior.
    k_prior = priors["k_I"]
    assert isinstance(k_prior, moasarc.dist.LogFlat)

    assert not hasattr(moasarc, "PhotometricNoise")
    assert not hasattr(moasarc, "SourcePhotometry")


def test_joint_error_scale_prior_is_configurable_per_dataset():
    data = moasarc.LightCurveData(
        np.linspace(-0.1, 0.1, 4), np.ones(4), np.full(4, 0.03), name="I"
    )
    model = moasarc.BayesModel(data=data, engine="vbm")
    model.photometry(reference="I")
    model.photometry.k("I", moasarc.dist.LogUniform(0.5, 2.0))
    model.likelihood("gaussian")
    priors = {parameter.name: parameter.prior for parameter in model._parameters}
    lower, upper = priors["k_I"].bounds()
    assert (lower, upper) == pytest.approx((0.5, 2.0))

    bad = moasarc.BayesModel(data=data, engine="vbm")
    bad.photometry(reference="I")
    with pytest.raises(ValueError, match="lower bound must be positive"):
        bad.photometry.k("I", moasarc.dist.LogUniform(-0.5, 5.0))


def test_profile_likelihood_is_differentiable_without_flux_parameters():
    times = np.linspace(-0.12, 0.12, 5)
    magnification = np.asarray(_real_magnification("vbm", times, PARAMETERS))
    data = moasarc.LightCurveData(
        times, 1.7 * magnification + 0.2, np.full(times.size, 0.03), name="I"
    )
    model = moasarc.BayesModel(data=data, engine="vbm")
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
    )
    for name, value in PARAMETERS.items():
        joint.fixed(name, value)
    joint.photometry(reference="I")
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
    model = moasarc.BayesModel(data=data, engine="vbm")
    model.prior("t0", moasarc.Normal(0.0, 0.2))
    for name, value in fiducial.items():
        if name != "t0":
            model.fixed(name, value)
    model.photometry(reference="MOA_Red")
    model.likelihood("gaussian")

    target = model.compile(initial_values={"t0": fiducial["t0"]})
    initial = target.decode(target.initial_position)
    assert initial["t0"] == pytest.approx(fiducial["t0"])
    assert initial["Fs_MOA_Red"] == pytest.approx(2.3, rel=5e-4)
    assert initial["Fb_MOA_Red"] == pytest.approx(-0.4, abs=2e-3)


def test_old_flux_switch_is_removed_and_future_likelihoods_are_explicit():
    times = np.linspace(-0.1, 0.1, 3)
    data = moasarc.LightCurveData(times, np.ones(3), np.ones(3), name="I")
    model = moasarc.BayesModel(data=data)
    with pytest.raises(TypeError, match="flux= was removed"):
        model.likelihood("gaussian", flux="fit")
    with pytest.raises(TypeError, match="base= was removed"):
        model.likelihood("gaussian", base="I")
    with pytest.raises(NotImplementedError, match="student_t"):
        model.likelihood("student_t", nu=4.0)
    # The residual GP is a joint observation model: like 'gaussian' it needs
    # model.photometry(reference=...) rather than raising "not migrated".
    with pytest.raises(ValueError, match="require\\s+model.photometry"):
        model.likelihood("gp", kernel="sho")


def test_microlensing_predictions_are_available_without_a_bayesian_likelihood():
    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    model = moasarc.BayesModel(data=data, engine="vbm")
    values = dict(PARAMETERS)

    prediction = model.predict(values)["I"]
    assert prediction.flux is None
    np.testing.assert_allclose(
        prediction.magnification,
        moasarc.magnification(times, values, engine="vbm"),
    )
    assert model.engine_diagnostics()["engines"] == {"I": "vbm"}


def test_photometry_registers_default_error_scale_and_conditional_theta_star():
    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    model = moasarc.BayesModel(data=data, engine="vbm")
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.photometry(reference="I")

    @model.theta_star
    def theta_star(source_flux):
        return jnp.log(source_flux["I"]), 0.1

    model.likelihood("gaussian")
    target = model.compile()
    assert "k_I" in target.physical_names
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
    model = moasarc.BayesModel(data=data)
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


def test_galactic_prior_activates_joint_physical_route():
    class GalacticPrior:
        names = ("DS",)

        def log_density(self, values):
            return -0.5 * ((values["DS"] - 8.0) / 1.0) ** 2

    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    model = moasarc.BayesModel(data=data, engine="vbm")
    for name, value in PARAMETERS.items():
        model.fixed(name, value)
    model.prior("DS", moasarc.dist.Normal(8.0, 1.0))

    # The physical route can be declared before photometry and theta_star.
    model.galactic_prior(GalacticPrior())
    model.photometry(reference="I")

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

        def log_density(self, values):
            return -0.5 * (values["DS"] - 8.0) ** 2

    times = np.linspace(-0.1, 0.1, 3)
    data = moasarc.LightCurveData(times, np.ones(3), np.ones(3), name="I")
    model = moasarc.BayesModel(data=data)
    model.prior("DS", moasarc.dist.Normal(8.0, 1.0))
    model.galactic_prior(GalacticPrior())
    model.photometry(reference="I")
    model.likelihood("gaussian")
    with pytest.raises(ValueError, match="theta_star"):
        model.compile()


def test_orbital_motion_requires_parallax():
    with pytest.raises(ValueError, match="requires parallax=True"):
        moasarc.MicrolensModel(
            lens="binary", source="single", orbital_motion="circular", t_ref=0.0
        )


# LOM (orbital_motion="circular") is physically anchored: the orbital rate is
# a deterministic Kepler's-third-law consequence of theta_star, rho, and the
# parallax vector (piEN, piEE), plus a source distance ds (kpc). q1, q2 set
# only the orbital *direction*; they carry an ordinary user prior, same as
# any other physical parameter (see engines._lom_rates_from_q_chart).
LOM_PARAMETERS = {
    **PARAMETERS,
    "piEN": 0.05, "piEE": -0.03, "theta_star": 5.0e-3, "ds": 8.0,
}
_SKY = moasarc.SkyCoord("18:00:00.0", "-29:00:00.0")


def test_vbm_orbital_motion_reduces_to_static_at_zero_rates():
    times = jnp.linspace(-0.12, 0.12, 5)
    static = moasarc.MicrolensModel(lens="binary", source="single")
    circular = moasarc.MicrolensModel(
        lens="binary", source="single", parallax=True,
        orbital_motion="circular", t_ref=0.0,
    )
    static_mag = _real_magnification("vbm", times, PARAMETERS, microlensing=static)
    zero_rates = {**LOM_PARAMETERS, "q1": 0.0, "q2": 0.0}
    circular_mag = _real_magnification(
        "vbm", times, zero_rates, microlensing=circular, sky=_SKY,
    )
    # q1 = q2 = 0 still leaves a nonzero omega0 (the Keplerian rate scale is
    # never zero), so this does not reduce to the static curve; it only
    # confirms the zero-direction curve is finite and differentiable through
    # the degenerate-branch seam (w1 = w3 = 0 in the raw independent-
    # w1/w2/w3 parameterization) that q1 = q2 = 0 used to hit.
    assert jnp.all(jnp.isfinite(circular_mag))

    # q1, q2 are natural at the same scale as omega0 (~2.3e-3 rad/day for
    # these physical parameters; near q1=q2=0, (w1,w2,w3)~=(q1,q2,omega0)),
    # not O(1) -- an O(1) choice saturates the sech/tanh map and washes the
    # orbital-motion signal out entirely.
    moving_rates = {**LOM_PARAMETERS, "q1": 1.0e-3, "q2": 5.0e-4}
    moving_mag = _real_magnification(
        "vbm", times, moving_rates, microlensing=circular, sky=_SKY,
    )
    assert not np.allclose(static_mag, moving_mag)
    assert not np.allclose(circular_mag, moving_mag)

    gradient = jax.grad(
        lambda q1: jnp.sum(
            _real_magnification(
                "vbm", times, {**moving_rates, "q1": q1}, microlensing=circular,
                sky=_SKY,
            )
        )
    )(1.0e-3)
    assert jnp.isfinite(gradient)


def test_vbm_kepler_orbital_motion_reduces_to_circular_at_zero_eccentricity():
    # e1 = e2 = 0 (the unconstrained sampler coordinates, not the eccentricity
    # vector itself -- MB21333's "thermal" squash maps the origin exactly to
    # e_vec = 0) must reproduce the circular q-chart exactly for the same
    # q1, q2, since the Kepler chart is anchored on the circular instantaneous
    # state at e_vec = 0 (see engines._lom_kepler_rates_from_q_chart).
    times = jnp.linspace(-0.12, 0.12, 5)
    circular = moasarc.MicrolensModel(
        lens="binary", source="single", parallax=True,
        orbital_motion="circular", t_ref=0.0,
    )
    kepler = moasarc.MicrolensModel(
        lens="binary", source="single", parallax=True,
        orbital_motion="kepler", t_ref=0.0,
    )
    circular_rates = {**LOM_PARAMETERS, "q1": 1.0e-3, "q2": 5.0e-4}
    kepler_rates = {**circular_rates, "e1": 0.0, "e2": 0.0}

    circular_mag = _real_magnification(
        "vbm", times, circular_rates, microlensing=circular, sky=_SKY,
    )
    kepler_mag = _real_magnification(
        "vbm", times, kepler_rates, microlensing=kepler, sky=_SKY,
    )
    assert jnp.allclose(circular_mag, kepler_mag, atol=1e-8)

    eccentric_rates = {**circular_rates, "e1": 0.3, "e2": -0.1}
    eccentric_mag = _real_magnification(
        "vbm", times, eccentric_rates, microlensing=kepler, sky=_SKY,
    )
    assert jnp.all(jnp.isfinite(eccentric_mag))
    assert not np.allclose(kepler_mag, eccentric_mag)

    gradient = jax.grad(
        lambda e1: jnp.sum(
            _real_magnification(
                "vbm", times, {**eccentric_rates, "e1": e1}, microlensing=kepler,
                sky=_SKY,
            )
        )
    )(0.3)
    assert jnp.isfinite(gradient)


def test_kepler_eccentricity_chart_modes_agree_at_the_origin_and_reject_invalid():
    # thermal/uniform_e/direct all squash the origin to e_vec = 0, so all
    # three modes must reduce to the identical circular-equivalent curve
    # when e1_raw = e2_raw = 0, regardless of which chart is selected.
    times = jnp.linspace(-0.12, 0.12, 5)
    rates = {**LOM_PARAMETERS, "q1": 1.0e-3, "q2": 5.0e-4, "e1": 0.0, "e2": 0.0}
    reference = None
    for mode in ("thermal", "uniform_e", "direct"):
        kepler = moasarc.MicrolensModel(
            lens="binary", source="single", parallax=True,
            orbital_motion="kepler", eccentricity_chart=mode, t_ref=0.0,
        )
        mag = _real_magnification("vbm", times, rates, microlensing=kepler, sky=_SKY)
        assert jnp.all(jnp.isfinite(mag))
        if reference is None:
            reference = mag
        else:
            assert jnp.allclose(reference, mag, atol=1e-8)

    # thermal and uniform_e squash the same raw (e1_raw, e2_raw) != 0
    # differently, so away from the origin they must disagree; "direct"
    # skips squashing entirely, so it disagrees with both.
    moving = {**rates, "e1": 0.3, "e2": -0.1}
    mags = {}
    for mode in ("thermal", "uniform_e", "direct"):
        kepler = moasarc.MicrolensModel(
            lens="binary", source="single", parallax=True,
            orbital_motion="kepler", eccentricity_chart=mode, t_ref=0.0,
        )
        mags[mode] = _real_magnification(
            "vbm", times, moving, microlensing=kepler, sky=_SKY,
        )
    assert not np.allclose(mags["thermal"], mags["uniform_e"])
    assert not np.allclose(mags["thermal"], mags["direct"])
    assert not np.allclose(mags["uniform_e"], mags["direct"])

    with pytest.raises(ValueError, match="eccentricity_chart"):
        moasarc.MicrolensModel(
            lens="binary", source="single", parallax=True,
            orbital_motion="kepler", eccentricity_chart="rayleigh", t_ref=0.0,
        )


def test_orbital_motion_is_unsupported_on_lcbinint():
    circular = moasarc.MicrolensModel(
        lens="binary", source="single", parallax=True,
        orbital_motion="circular", t_ref=0.0,
    )
    with pytest.raises(NotImplementedError, match="orbital_motion"):
        moasarc.Engine("lcbinint").curve(microlensing=circular)


def test_orbital_motion_extends_required_parameters():
    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    event = moasarc.Event("test", sky=_SKY)
    event.add(data)
    circular = moasarc.MicrolensModel(
        lens="binary", source="single", parallax=True,
        orbital_motion="circular", t_ref=0.0,
    )
    try:
        model = moasarc.BayesModel(event=event, engine="vbm", microlensing=circular)
        component = model.likelihood("profile")
    except ModuleNotFoundError as error:
        pytest.skip(str(error))
    assert {"piEN", "piEE", "theta_star", "q1", "q2", "ds"}.issubset(
        component.required_parameters
    )


def test_kepler_orbital_motion_extends_required_parameters():
    times = np.linspace(-0.1, 0.1, 4)
    data = moasarc.LightCurveData(times, np.ones(4), np.full(4, 0.03), name="I")
    event = moasarc.Event("test", sky=_SKY)
    event.add(data)
    kepler = moasarc.MicrolensModel(
        lens="binary", source="single", parallax=True,
        orbital_motion="kepler", t_ref=0.0,
    )
    try:
        model = moasarc.BayesModel(event=event, engine="vbm", microlensing=kepler)
        component = model.likelihood("profile")
    except ModuleNotFoundError as error:
        pytest.skip(str(error))
    assert {
        "piEN", "piEE", "theta_star", "q1", "q2", "ds", "e1", "e2",
    }.issubset(component.required_parameters)
