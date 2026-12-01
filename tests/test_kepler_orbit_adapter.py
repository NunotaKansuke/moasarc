"""Focused validation for the unified circular/Kepler orbit target route."""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import moasarc
from moasarc._orbits import kepler_orbital_motion


def _theta():
    return jnp.asarray(
        (9488.0, np.log(20.0), 0.1, np.log(0.1), np.log(1.2), -1.0, 0.3),
        dtype=jnp.float64,
    )


def _adapter(mode="thermal"):
    return moasarc.KeplerOrbitPhysicalAdapter(
        config=moasarc.KeplerOrbitAdapterConfig(
            ds_config=moasarc.DSRawConfig("logit", 0.1, 15.9),
            eccentricity_mode=mode,
            lom_reference_epoch=9488.0,
        )
    )


def test_kepler_contract_and_eccentricity_modes_are_explicit():
    for mode, convention in (
        ("thermal", "e*(cos(omega),sin(omega))"),
        ("uniform_e", "sqrt(e)*(cos(omega),sin(omega))"),
        ("rayleigh", "direct_cartesian_disk"),
    ):
        adapter = _adapter(mode)
        assert adapter.sampler_coordinate_names == ("DS_raw", "q1", "q2", "a1", "a2")
        assert adapter.physical_output_names == (
            "g1", "g2", "g3", "lom_szs", "lom_ar"
        )
        assert adapter.metadata()["configuration"]["eccentricity_coordinate_convention"] == convention


def test_eccentricity_natural_coordinates_match_uniform_and_thermal_maps():
    a1, a2 = 0.6, -0.8
    radius = np.hypot(a1, a2)
    thermal = _adapter("thermal").decode_raw(
        jnp.asarray((0.2, 0.01, -0.02, a1, a2), dtype=jnp.float64),
        _theta(), 0.0048, 0.021, -0.034,
    )
    thermal_expected_radius = np.sqrt(-np.expm1(-0.5 * radius**2))
    thermal_expected = thermal_expected_radius * np.asarray((a1, a2)) / radius
    np.testing.assert_allclose(thermal.eccentricity_vector, thermal_expected)
    np.testing.assert_allclose(thermal.eccentricity_coordinates, thermal_expected)

    uniform = _adapter("uniform_e").decode_raw(
        jnp.asarray((0.2, 0.01, -0.02, a1, a2), dtype=jnp.float64),
        _theta(), 0.0048, 0.021, -0.034,
    )
    uniform_expected_radius = -np.expm1(-0.5 * radius**2)
    uniform_expected = uniform_expected_radius * np.asarray((a1, a2)) / radius
    np.testing.assert_allclose(uniform.eccentricity_vector, uniform_expected)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(uniform.eccentricity_coordinates)),
        np.sqrt(uniform_expected_radius),
    )
    np.testing.assert_allclose(
        np.asarray(uniform.eccentricity_coordinates) / np.linalg.norm(
            np.asarray(uniform.eccentricity_coordinates)
        ),
        np.asarray((a1, a2)) / radius,
    )
    batched = moasarc.kepler_eccentricity_vector(
        jnp.asarray((0.0, a1)), jnp.asarray((0.0, a2)), mode="uniform_e"
    )
    assert np.isfinite(np.asarray(batched)).all()


def test_e0_is_circular_q_limit_and_lom_ar_is_one():
    adapter = _adapter()
    raw = jnp.asarray((0.2, 0.01, -0.02, 0.0, 0.0), dtype=jnp.float64)
    theta = _theta()
    state = adapter.decode_raw(raw, theta, 0.0048, 0.021, -0.034)
    expected = moasarc.circular_gamma_from_q(
        raw[:3], theta, 0.0048, 0.021, -0.034,
        ds_config=adapter.config.ds_config,
        rho_max=adapter.config.rho_max,
        kappa=adapter.config.kappa,
        gravitational_constant=adapter.config.gravitational_constant,
    )
    np.testing.assert_allclose(state.gamma, expected, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(state.eccentricity_vector, 0.0, atol=0.0)
    assert np.isfinite(float(state.lom_szs))
    np.testing.assert_allclose(state.lom_ar, 1.0, rtol=0.0, atol=0.0)


def test_kepler_jacobian_matches_finite_difference_and_jit():
    adapter = _adapter()
    raw = jnp.asarray((0.2, 0.01, -0.02, 0.24, -0.17), dtype=jnp.float64)
    theta = _theta()

    def natural(point):
        state = adapter.decode_raw(point, theta, 0.0048, 0.021, -0.034)
        return state.gapmoe_coordinates[9:14]

    analytic = np.asarray(
        adapter.jacobian_from_raw(raw, theta, 0.0048, 0.021, -0.034)
    )
    autodiff = np.asarray(jax.jacfwd(natural)(raw))
    np.testing.assert_allclose(analytic, autodiff, rtol=2e-11, atol=2e-12)
    finite = np.empty((5, 5), dtype=float)
    step = 2.0e-6
    raw_np = np.asarray(raw)
    for column in range(5):
        plus, minus = raw_np.copy(), raw_np.copy()
        plus[column] += step
        minus[column] -= step
        finite[:, column] = (np.asarray(natural(plus)) - np.asarray(natural(minus))) / (2.0 * step)
    np.testing.assert_allclose(analytic, finite, rtol=5e-7, atol=4e-9)
    value, gradient = jax.value_and_grad(
        lambda point: adapter.decode_raw(point, theta, 0.0048, 0.021, -0.034).log_abs_det_orbit_wrt_raw
    )(raw)
    jit_value, jit_gradient = jax.jit(
        jax.value_and_grad(
            lambda point: adapter.decode_raw(point, theta, 0.0048, 0.021, -0.034).log_abs_det_orbit_wrt_raw
        )
    )(raw)
    np.testing.assert_allclose(jit_value, value, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(jit_gradient, gradient, rtol=2e-11, atol=2e-11)
    assert np.isfinite(np.asarray(gradient)).all()


def test_eccentricity_boundary_is_strict_and_finite():
    theta = _theta()
    for mode in ("thermal", "uniform_e", "rayleigh"):
        state = _adapter(mode).decode_raw(
            jnp.asarray((0.2, 0.01, -0.02, 100.0, -100.0), dtype=jnp.float64),
            theta,
            0.0048,
            0.021,
            -0.034,
        )
        assert float(state.eccentricity_magnitude) < 1.0
        assert np.isfinite(np.asarray(state.eccentricity_vector)).all()
        assert np.isfinite(np.asarray(state.gamma)).all()


def _pipeline_model(adapter):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    for name in ("t0", "tE", "u0", "rho", "q", "s", "alpha"):
        model.fixed(name, {"t0": 9488.0, "tE": 20.0, "u0": 0.1,
                           "rho": 0.01, "q": 0.1, "s": 1.2, "alpha": 0.3}[name])
    model.fixed("theta_star", 0.0048)
    model.fixed("piEN", 0.021)
    model.fixed("piEE", -0.034)
    for name in adapter.sampler_coordinate_names:
        model.prior(name, moasarc.Normal(0.0, 1.0))
    if adapter.kind == "kepler":
        @model.likelihood
        def likelihood(g1, g2, g3, lom_szs, lom_ar):
            return -0.5 * (g1 * g1 + g2 * g2 + g3 * g3 + lom_szs * lom_szs + (lom_ar - 1.0) ** 2)
    else:
        @model.likelihood
        def likelihood(g1, g2, g3):
            return -0.5 * (g1 * g1 + g2 * g2 + g3 * g3)
    return model


def test_compiled_target_injects_derived_values_and_nuts_route():
    adapter = _adapter()
    target = _pipeline_model(adapter).compile(
        parameterization=moasarc.ParameterizationConfig(
            orbit="kepler", orbit_adapter=adapter, parallax="direct"
        ),
        jit=False,
    )
    decoded = target.decode(target.initial_position)
    assert set(("g1", "g2", "g3", "lom_szs", "lom_ar")) <= set(decoded)
    assert set(("g1", "g2", "g3", "lom_szs", "lom_ar")) <= set(target.decode_samples(
        np.broadcast_to(target.initial_position, (1, 2, target.dimension))
    ))
    check = target.check_gradients()
    assert check.finite
    metadata = target.metadata()["parameterization"]
    assert metadata["orbit_adapter"]["configuration"]["lom_reference_epoch"] == 9488.0
    assert metadata["orbit_adapter"]["orbit_jacobian_owner"] == "kepler_orbit_physical_adapter"

    result = target.model.nuts(
        parameterization=moasarc.ParameterizationConfig(
            orbit="kepler", orbit_adapter=adapter, parallax="direct"
        ),
        num_warmup=5,
        num_samples=8,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        init_param={"DS_raw": 0.0, "q1": 0.0, "q2": 0.0, "a1": 0.0, "a2": 0.0},
    )
    assert result.samples["g1"].shape == (1, 8)
    assert result.attempts[-1].target.parameterization.orbit_adapter is adapter


def test_kepler_derived_block_connects_to_moasarc_geometry_at_circular_pivot():
    from moasarc._geometry import PreparedGeometry

    adapter = _adapter()
    geometry = PreparedGeometry(
        moasarc.MicrolensModel(orbital_motion="kepler", t_ref=9488.0)
    )
    times = jnp.asarray((9487.5, 9488.0, 9488.5), dtype=jnp.float64)
    theta = _theta()

    def evaluate(raw):
        state = adapter.decode_raw(raw, theta, 0.0048, 0.021, -0.034, safe=True)
        values = {
            "t0": 9488.0, "tE": 20.0, "u0": 0.1, "rho": 0.01,
            "q": 0.1, "s": 1.2, "alpha": 0.3,
            "g1": state.gamma[0], "g2": state.gamma[1], "g3": state.gamma[2],
            "lom_szs": state.lom_szs, "lom_ar": state.lom_ar,
        }
        return geometry.evaluate(times, *geometry.pack(values))[0].sum()

    value, gradient = jax.value_and_grad(evaluate)(
        jnp.asarray((0.2, 0.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    )
    assert np.isfinite(float(value))
    assert np.isfinite(np.asarray(gradient)).all()


def test_kepler_propagation_has_finite_value_and_gradient_at_exact_circular_state():
    times = jnp.asarray((9487.0, 9488.0, 9489.0), dtype=jnp.float64)
    circular_ar = 1.0 - 1.0e-8  # the kernel adds the matching branch epsilon

    def evaluate(point):
        state = kepler_orbital_motion(
            times,
            point[0], point[1], point[2], point[3], point[4], point[5], point[6],
            9488.0,
        )
        return jnp.sum(state.separation + state.angle + state.line_of_sight_separation)

    point = jnp.asarray((1.2, 0.3, 0.0, 0.01, 0.0, 0.0, circular_ar), dtype=jnp.float64)
    value, gradient = jax.value_and_grad(evaluate)(point)
    state = kepler_orbital_motion(
        times, point[0], point[1], point[2], point[3], point[4], point[5], point[6],
        9488.0,
    )
    np.testing.assert_allclose(np.asarray(state.separation), 1.2, rtol=0.0, atol=2e-10)
    np.testing.assert_allclose(
        np.asarray(state.angle), np.asarray((0.29, 0.3, 0.31)), rtol=0.0, atol=2e-10
    )
    np.testing.assert_allclose(np.asarray(state.line_of_sight_separation), 0.0, atol=2e-10)
    assert np.isfinite(float(value))
    assert np.isfinite(np.asarray(gradient)).all()


def test_circular_adapter_uses_the_same_compiled_target_route():
    chart = moasarc.VelocityStereographicOrbitChart(
        ds_bounds=(0.1, 15.9),
        velocity_scales=(0.3, 0.5),
        old_ratio_center=(0.2, 1.0),
        old_ratio_scales=(0.3, 0.3),
        lom_reference_epoch=9488.0,
    )
    adapter = moasarc.CircularOrbitPhysicalAdapter(chart)
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    for name, value in {
        "t0": 9488.0, "tE": 20.0, "u0": 0.1, "rho": 0.01,
        "q": 0.1, "s": 1.2, "alpha": 0.3, "theta_star": 0.0048,
        "piEN": 0.021, "piEE": -0.034,
    }.items():
        model.fixed(name, value)
    for name in adapter.sampler_coordinate_names:
        model.prior(name, moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(g1, g2, g3):
        return -0.5 * (g1 * g1 + g2 * g2 + g3 * g3)

    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(
            orbit="circular", orbit_adapter=adapter, parallax="direct"
        ),
        jit=False,
    )
    decoded = target.decode(target.initial_position)
    assert set(("g1", "g2", "g3")) <= set(decoded)
    assert target.check_gradients().finite
    assert target.metadata()["parameterization"]["orbit_adapter"]["physical_output_names"] == [
        "g1", "g2", "g3"
    ]


def test_reference_epoch_mismatch_is_rejected():
    adapter = moasarc.KeplerOrbitPhysicalAdapter(
        config=moasarc.KeplerOrbitAdapterConfig(lom_reference_epoch=9488.0)
    )
    model = _pipeline_model(adapter)
    model.microlensing = moasarc.MicrolensModel(orbital_motion="kepler", t_ref=9489.0)
    with pytest.raises(ValueError, match="reference epoch"):
        model.compile(
            parameterization=moasarc.ParameterizationConfig(
                orbit="kepler", orbit_adapter=adapter, parallax="direct"
            ),
            jit=False,
        )
