import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from types import SimpleNamespace

import moasarc
from moasarc.galactic import _GalacticPriorTerm
from moasarc.target import CompiledTarget


class _Provider:
    names = ("theta_star", "Fs_V", "Fs_I")

    def __init__(self, *, mode="joint_cmd", interpolation="bilinear", sampled_distance=True):
        self._mode = mode
        self._interpolation = interpolation
        self._sampled_distance = sampled_distance

    def metadata(self):
        result = {
            "mode": self._mode,
            "include_event_rate": True,
            "theta_star_owned": self._mode == "joint_cmd",
            "murel_interpolation": self._interpolation,
            "sampled_distance": self._sampled_distance,
            "units": {"theta_star": "mas", "Fs_V": "flux", "Fs_I": "flux"},
        }
        if self._mode == "joint_cmd":
            result["calibration"] = {
                "bands": {
                    "V": {"flux_name": "Fs_V", "zero_point": 25.0, "flux_unit": 1.0, "extinction_convention": "apparent"},
                    "I": {"flux_name": "Fs_I", "zero_point": 24.0, "flux_unit": 1.0, "extinction_convention": "apparent"},
                },
                "reference_band": "I", "color_bands": ("V", "I"),
            }
        return result

    def log_density(self, values):
        return -0.5 * values["theta_star"] ** 2


def _joint_model(source_prior):
    event = moasarc.Event("joint")
    event.add(moasarc.LightCurveData(np.array([0.0, 0.1]), np.ones(2), np.ones(2), name="V"))
    event.add(moasarc.LightCurveData(np.array([0.0, 0.1]), np.ones(2), np.ones(2), name="I"))
    model = moasarc.BayesModel(
        event=event, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    for name, value in {"t0": 0.0, "tE": 1.0, "u0": 0.1, "alpha": 0.2, "s": 1.0, "q": 0.1, "rho": 0.01}.items():
        model.fixed(name, value)
    model.photometry(reference="I")
    model.prior("Fs_V", source_prior)
    model.prior("Fs_I", source_prior)
    for dataset in ("V", "I"):
        model.prior(f"Fb_{dataset}", moasarc.Normal(0.0, 1.0))
        model.fixed(f"log_k_{dataset}", 0.0)
    model.galactic_prior(_Provider())
    model.theta_star(provider_owned=True)
    # The compile-time Galactic ownership check is independent of a native
    # magnification engine.  A minimal already-assembled Gaussian marker keeps
    # this test runnable in the contract-only checkout.
    model._pending_light_curve = SimpleNamespace(likelihood="gaussian")
    model._likelihood_configured = True
    model._source_flux_chart = {"reference": "Fs_I", "names": ("Fs_V", "Fs_I")}
    return model


def test_joint_cmd_requires_neutral_cmd_flux_support_not_independent_prior():
    with pytest.raises(ValueError, match="independent Fs/CMD prior: Fs_I, Fs_V"):
        _joint_model(moasarc.LogNormal(1.0, 1.0)).compile(jit=False)

    target = _joint_model(moasarc.CmdFluxSupport()).compile(jit=False)
    assert "galactic_prior" in target.metadata()["terms"]
    assert "theta_star_relation" not in target.metadata()["terms"]


def test_provider_normalizes_smooth_alias_and_rejects_sampled_nearest():
    term = _GalacticPriorTerm(_Provider(interpolation="smooth"))
    assert term.provider_metadata["murel_interpolation"] == "bilinear"
    smooth = _GalacticPriorTerm(_Provider(interpolation="smoothstep"))
    assert smooth.provider_metadata["murel_interpolation"] == "smoothstep"
    with pytest.raises(ValueError, match="bilinear murel"):
        _GalacticPriorTerm(_Provider(interpolation="nearest", sampled_distance=True))
    # Marginalized distances do not cross an interpolation pair boundary.
    _GalacticPriorTerm(_Provider(interpolation="nearest", sampled_distance=False))


def test_provider_rejects_unknown_units_and_non_square_cmd_map():
    class BadUnit(_Provider):
        def metadata(self):
            result = super().metadata()
            result["units"]["theta_star"] = "furlong"
            return result

    with pytest.raises(ValueError, match="unknown unit"):
        _GalacticPriorTerm(BadUnit())

    class ThreeFlux(_Provider):
        names = ("theta_star", "Fs_V", "Fs_I", "Fs_R")

        def metadata(self):
            result = super().metadata()
            result["units"]["Fs_R"] = "flux"
            result["calibration"]["bands"]["R"] = {
                "flux_name": "Fs_R", "zero_point": 23.0,
                "flux_unit": 1.0, "extinction_convention": "apparent",
            }
            return result

    with pytest.raises(ValueError, match="exactly two CMD bands"):
        _GalacticPriorTerm(ThreeFlux())


def test_provider_term_has_finite_reverse_gradient_in_named_values():
    term = _GalacticPriorTerm(_Provider())
    derivative = jax.grad(
        lambda theta: term.log_density({"theta_star": theta, "Fs_V": 1.0, "Fs_I": 1.0})
    )(jnp.asarray(0.3))
    assert float(derivative) == pytest.approx(-0.3)


@pytest.mark.parametrize("support", [None, {"DS": (1.5, 15.5), "DL": (0.5, 14.5)}])
def test_static_gapmoe_uses_conditional_radius_and_preserves_density(support):
    from gapmoe.moasarc_provider import MagnitudeCalibration, MoasarcGalaxyProvider

    class Galaxy:
        param_type = SimpleNamespace(uses_mu_physical=True)
        physical = SimpleNamespace(density=SimpleNamespace(murel=SimpleNamespace(distance_support_kpc=support)))

        def provider_metadata(self):
            return {
                "param_names": ("DL", "DS"),
                "units": {"DL": "kpc", "DS": "kpc"},
                "required_context": {"thS": "mas"},
                "sampled_distance": True,
                "murel_interpolation": "bilinear",
                "include_event_rate": True,
            }

        def source_radius(self, *, ds, magnitudes, context):
            color = magnitudes["V"] - magnitudes["I"]
            return SimpleNamespace(
                median_rsun=jnp.where(ds < 12, jnp.exp(0.1 * color), jnp.nan),
                sigma_log_rsun=jnp.where(ds < 12, 0.1 + 0.01 * ds, jnp.nan),
            )

        def log_joint_density(self, theta, *, magnitudes, context, theta_star_mas):
            ds = theta[1]
            center = 0.1 * (magnitudes["V"] - magnitudes["I"]) + jnp.log(0.004650467260962157 / ds)
            return -0.5 * ((jnp.log(theta_star_mas) - center) / (0.1 + 0.01 * ds))**2

    provider = MoasarcGalaxyProvider(
        Galaxy(), mode="joint_cmd", theta_star_owned=True, reference_band="I",
        color_bands=("V", "I"),
        calibrations={
            "I": MagnitudeCalibration("Fs_I", 24.0),
            "V": MagnitudeCalibration("Fs_V", 25.0),
        },
    )
    model = moasarc.BayesModel(
        event=moasarc.Event("radius-test"), microlensing=moasarc.MicrolensModel()
    )
    for name, distribution in {
        "DL": moasarc.Uniform(0.1, 15.0),
        "DS": moasarc.Uniform(0.1, 16.0),
        "theta_star": moasarc.LogFlat(),
        "Fs_I": moasarc.CmdFluxSupport(),
        "Fs_V": moasarc.CmdFluxSupport(),
    }.items():
        model.prior(name, distribution)
    model.galactic_prior(provider)
    term = model._galactic_prior_term
    init = {"DL": 6.0, "DS": 8.0, "theta_star": 0.0007, "Fs_I": 2.0, "Fs_V": 1.0}
    conditioned = CompiledTarget(model, initial_values=init)
    assert conditioned.coordinate_names[-1] == "z_theta_star_conditional"
    assert ("z_galactic_DS" in conditioned.coordinate_names) == (support is not None)
    assert ("z_galactic_DL" in conditioned.coordinate_names) == (support is not None)
    center, _ = term.source_radius_condition[1](init)
    from_cmd = CompiledTarget(model, initial_values={k: v for k, v in init.items() if k != "theta_star"})
    np.testing.assert_allclose(from_cmd.decode(from_cmd.initial_position)["theta_star"], np.exp(center))
    term.source_radius_condition = None
    original = CompiledTarget(model, initial_values=init)
    assert "z_log_theta_star" in original.coordinate_names

    for ds, scale in ((8.0, 0.18), (13.0, 1.0)):
        values = {**init, "DS": ds}
        z = conditioned.encode(values)
        decoded = conditioned.decode(z)
        np.testing.assert_allclose(list(decoded.values()), [values[k] for k in decoded])
        np.testing.assert_allclose(conditioned.log_density(z),
                                   original.log_density(original.encode(values)) + np.log(scale))
        def jacobian(target):
            return jax.jacfwd(
                lambda point: jnp.stack([target.decode(point)[k] for k in values])
            )(target.encode(values))

        _, old_logdet = np.linalg.slogdet(jacobian(original))
        _, new_logdet = np.linalg.slogdet(jacobian(conditioned))
        np.testing.assert_allclose(new_logdet - old_logdet, np.log(scale), atol=1e-10)
        assert conditioned.check_gradients(z).finite


def test_conditional_radius_owner_requires_calibrated_fluxes():
    class InvalidConditionalOwner(_Provider):
        def __init__(self):
            super().__init__(mode="conditional", sampled_distance=False)

        def metadata(self):
            result = super().metadata()
            result["theta_star_owned"] = True
            return result

    event = moasarc.Event("conditional-owner")
    event.add(moasarc.LightCurveData(np.array([0.0]), np.ones(1), np.ones(1), name="I"))
    model = moasarc.BayesModel(
        event=event, microlensing=moasarc.MicrolensModel()
    )
    model.photometry(reference="I")
    model.prior("Fs_I", moasarc.LogNormal(1.0, 1.0))
    model.prior("Fb_I", moasarc.Normal(0.0, 1.0))
    model.fixed("log_k_I", 0.0)
    with pytest.raises(ValueError, match="calibration metadata"):
        model.galactic_prior(InvalidConditionalOwner())


@pytest.mark.parametrize("mode", [None, "conditional", "joint_cmd"])
def test_inference_selects_cmd_measure_with_population_radius(mode):
    class Galaxy:
        def moasarc_prior(self, *, mode, calibrations, theta_star_owned, context):
            assert theta_star_owned and context == {"test": 1}
            class Provider(_Provider):
                def metadata(self):
                    meta = super().metadata()
                    return dict(meta, mode=mode, theta_star_measure="log")
            return Provider()

    event = moasarc.Event("source-mode")
    for band in ("V", "I"):
        event.add(moasarc.LightCurveData(np.array([0.0]), np.ones(1), np.ones(1), name=band))
    model = moasarc.BayesModel(event=event, microlensing=moasarc.MicrolensModel())
    model.photometry(reference="I")
    if mode != "joint_cmd":
        for band in ("V", "I"):
            model.prior("Fs_" + band, moasarc.LogNormal(1., 1.))
    model.galactic_prior(Galaxy(), source_photometry=mode, source_from_provider=True,
                         calibrations={}, source_context={"test": 1})
    assert model._galactic_prior_term.mode == (mode or "conditional")
    assert model._theta_star_provider_owned
    model._pending_light_curve = SimpleNamespace(likelihood="gaussian")
    model._validate_configuration()


def test_derived_priors_add_to_galactic_density_and_validate_names():
    class Adapter:
        physical_output_names = ("A",)
        required_model_names = ("x",)

        def decode_values(self, values, safe=False):
            return {"A": values["x"]}, jnp.asarray(0.0)

    class Prov:
        names = ("A",)

        def metadata(self):
            return {
                "mode": "conditional", "include_event_rate": True,
                "murel_interpolation": "bilinear", "units": {"A": "AU"},
            }

        def log_density(self, values):
            return jnp.asarray(0.0)

    prior = moasarc.SoftLogUniform(1e-3, 100.0)
    term = _GalacticPriorTerm(
        Prov(), physical_adapter=Adapter(), derived_priors={"A": prior}
    )
    got = float(term.log_density({"x": jnp.asarray(3.0)}))
    assert got == pytest.approx(float(prior.jax_log_prob(jnp.asarray(3.0))))
    with pytest.raises(ValueError, match="not physical adapter outputs"):
        _GalacticPriorTerm(Prov(), physical_adapter=Adapter(), derived_priors={"B": prior})
    # density integrates to one over A (proper prior)
    grid = np.exp(np.linspace(np.log(1e-6), np.log(1e6), 200001))
    dens = np.exp(np.asarray(prior.jax_log_prob(jnp.asarray(grid))))
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, rel=1e-3)


def test_galactic_reference_velocity_follows_the_parallax_frame():
    class Galaxy:
        def provider_metadata(self):
            return {"required_context": {"vEarth": "AU/yr (N,E)"}}

        def moasarc_prior(self, *, mode, calibrations, theta_star_owned, context):
            class Provider(_Provider):
                def metadata(self):
                    return {
                        **super().metadata(),
                        "reference_velocity_auyr": context["vEarth"],
                    }
            return Provider(mode=mode, sampled_distance=False)

    t_ref = 9500.5
    full_jd = t_ref + 2450000
    roman = moasarc.Site("space", np.array([
        [full_jd - 1, 270.0, -12.0, .01], [full_jd + 1, 272.0, -11.0, .01],
    ]))
    event = moasarc.Event("Roman", sky=moasarc.SkyCoord(268.0, -29.0))
    for band in ("V", "I"):
        event.add(moasarc.LightCurveData(
            np.array([t_ref - .1, t_ref + .1]), np.ones(2), np.ones(2), name=band, site=roman,
        ))
    physics = moasarc.MicrolensModel(parallax=True, t_ref=t_ref)
    earth_physics = moasarc.MicrolensModel(parallax=True, t_ref=t_ref, reference_observer="earth")
    assert physics.resolve_reference_observer(tuple(event)) is roman
    roman_velocity = physics.reference_velocity(event)
    earth_velocity = earth_physics.reference_velocity(event)
    assert not np.allclose(roman_velocity, earth_velocity)

    model = moasarc.BayesModel(event=event, microlensing=physics)
    model.galactic_prior(Galaxy())
    np.testing.assert_allclose(model._galactic_prior_term.reference_velocity, roman_velocity)

    model = moasarc.BayesModel(event=event, microlensing=physics)
    with pytest.raises(ValueError, match="disagrees with the microlensing parallax reference"):
        model.galactic_prior(Galaxy(), source_context={"vEarth": earth_velocity})
    preset = Galaxy().moasarc_prior(
        mode="conditional", calibrations=None, theta_star_owned=False,
        context={"vEarth": earth_velocity},
    )
    with pytest.raises(ValueError, match="disagrees with the microlensing parallax reference"):
        model.galactic_prior(preset)
    model = moasarc.BayesModel(event=event, microlensing=earth_physics)
    model.galactic_prior(preset)
    np.testing.assert_allclose(model._galactic_prior_term.reference_velocity, earth_velocity)
    model.microlensing = physics
    with pytest.raises(ValueError, match="disagrees with the microlensing parallax reference"):
        model._validate_configuration()

    original = dict(t0=t_ref, tE=20., u0=.1, alpha=.3, piEN=.16, piEE=.13)
    rebased = moasarc.rebase_parallax_reference(
        **original, from_epoch=t_ref, to_epoch=t_ref, ra_deg=268., dec_deg=-29.,
        to_observer=roman,
    )

    def proper_motion(t_e, n, e, velocity):
        parallax = np.array([n, e])
        return 365.25 * .3 / t_e * parallax / np.linalg.norm(parallax) + .3 * np.linalg.norm(parallax) * np.array(velocity)

    np.testing.assert_allclose(
        proper_motion(original["tE"], original["piEN"], original["piEE"], earth_velocity),
        proper_motion(rebased.tE, rebased.piEN, rebased.piEE, roman_velocity),
        atol=1e-13,
    )


@pytest.mark.parametrize("relative_parallax", [None, .001, 1.5])
def test_sampled_distance_chart_preserves_physical_target(relative_parallax):
    parallax = relative_parallax is not None
    class Provider:
        names = ("DS", "rho", "theta_star", "piEN", "piEE") if parallax else ("DS", "DL")

        def metadata(self):
            units = {"DS": "kpc", "DL": "kpc", "rho": "dimensionless",
                     "piEN": "dimensionless", "piEE": "dimensionless", "theta_star": "mas"}
            return {
                "mode": "conditional", "include_event_rate": True,
                "murel_interpolation": "bilinear", "sampled_distance": True,
                "units": {name: units[name] for name in self.names},
                "distance_support_kpc": {"DS": (1.5, 15.5), "DL": (0.5, 14.5)},
            }

        def log_density(self, values):
            return -0.1 * (values["DS"] - 8.0) ** 2

    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("DS", moasarc.Uniform(.1, 16.0))
    initial = {"DS": 8.0}
    if parallax:
        model.fixed("rho", .001)
        model.fixed("theta_star", .001)
        model.prior("piEN", moasarc.Uniform(.00001, 2.))
        model.fixed("piEE", 0.)
        initial["piEN"] = relative_parallax
    else:
        model.prior("DL", moasarc.Uniform(.01, 16.0))
        initial["DL"] = 3.0
    model.galactic_prior(Provider())
    target = CompiledTarget(model, initial_values=initial, jit=False)
    names = tuple(initial)
    z = target.initial_position
    assert "z_galactic_DS" in target.coordinate_names
    np.testing.assert_allclose([target.decode(z)[name] for name in names], list(initial.values()))
    jacobian = jax.jacfwd(lambda x: jnp.stack([target.decode(x)[name] for name in names]))(z)
    expected = -np.log(15.9)
    if parallax:
        expected -= np.log(1.99999)
    else:
        expected -= np.log(15.99)
    np.testing.assert_allclose(target.log_density(z) - np.linalg.slogdet(jacobian)[1], expected)
    for extreme in (-20., 20.):
        indices = [i for i, name in enumerate(target.coordinate_names) if name.startswith("z_galactic_")]
        positions = jnp.asarray(z).at[jnp.asarray(indices)].set(extreme)
        values = target.decode(positions)
        ds = values["DS"]
        dl = 1 / (1 / ds + relative_parallax) if parallax else values["DL"]
        assert 1.5 < ds < 15.5
        assert .5 < dl < min(14.5, ds)
        assert np.isfinite(jax.grad(target.log_density)(positions)).all()
    with pytest.raises(ValueError, match="DS must lie inside Galactic distance support"):
        CompiledTarget(model, initial_values={**initial, "DS": 15.8}, jit=False)


def test_distance_chart_intersects_narrow_priors_and_rejects_empty_support():
    from moasarc._galactic_distance import GalacticDistanceBlock

    support = ("ordered", {"DS": (1.5, 15.5), "DL": (0.5, 14.5)})
    parameters = [
        SimpleNamespace(name="DS", prior=moasarc.Uniform(4., 10.)),
        SimpleNamespace(name="DL", prior=moasarc.Uniform(5., 12.)),
    ]
    block = GalacticDistanceBlock(support, parameters, {})
    values, logdet = block.decode(jnp.zeros(2), {})
    np.testing.assert_allclose([values["DS"], values["DL"]], [7.5, 6.25])
    np.testing.assert_allclose(logdet, np.log(5. * 2.5 / 16.))
    parameters[0].prior = moasarc.Uniform(16., 20.)
    with pytest.raises(ValueError, match="disjoint support"):
        GalacticDistanceBlock(support, parameters, {})
