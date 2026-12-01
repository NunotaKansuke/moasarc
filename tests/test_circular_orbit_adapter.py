"""Golden and contract tests for the MB21333 circular physical adapter."""

import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import moasarc


DS_MIN = 0.1
DS_MAX = 15.9
DS_RAW_CENTER = math.log((9.8 - DS_MIN) / (DS_MAX - 9.8))
DS_RAW_SCALE = 0.3
RATIO_CENTER = jnp.asarray((0.2, 1.0), dtype=jnp.float64)
RATIO_SCALE = jnp.asarray((0.3, 0.3), dtype=jnp.float64)
RHO_MAX = 0.1
KAPPA = 8.1429
GRAVITATIONAL_CONSTANT = 2.959122082855911e-4


def _chart():
    return moasarc.VelocityStereographicOrbitChart(
        ds_bounds=(DS_MIN, DS_MAX),
        velocity_scales=(0.27700382, 0.50379525),
        old_ratio_center=(0.2, 1.0),
        old_ratio_scales=(0.3, 0.3),
        lom_reference_epoch=9488.0,
    )


def _adapter(chart):
    return moasarc.CircularOrbitPhysicalAdapter(
        chart,
        config=moasarc.CircularOrbitAdapterConfig(
            ds_config=moasarc.DSRawConfig("logit", DS_MIN, DS_MAX),
            ds_raw_center=DS_RAW_CENTER,
            ds_raw_scale=DS_RAW_SCALE,
            rho_max=RHO_MAX,
            kappa=KAPPA,
            gravitational_constant=GRAVITATIONAL_CONSTANT,
        ),
    )


def _inputs():
    new = jnp.asarray((0.31, -0.47, 0.62), dtype=jnp.float64)
    theta = jnp.asarray(
        (0.23, math.log(27.4), -0.17, math.log(0.08), math.log(1.13), -0.4, 0.37),
        dtype=jnp.float64,
    )
    theta_star = jnp.asarray(0.0048, dtype=jnp.float64)
    pi_en = jnp.asarray(0.021, dtype=jnp.float64)
    pi_ee = jnp.asarray(-0.034, dtype=jnp.float64)
    return new, theta, theta_star, pi_en, pi_ee


def _reference_from_old(old, theta, theta_star, pi_en, pi_ee):
    """Independent transcription of the old MB21333 circular map."""

    raw_ds = DS_RAW_CENTER + DS_RAW_SCALE * old[0]
    ratio1, ratio2 = RATIO_CENTER + RATIO_SCALE * old[1:]
    ds = DS_MIN + (DS_MAX - DS_MIN) * jax.nn.sigmoid(raw_ds)
    rho = RHO_MAX * jax.nn.sigmoid(theta[5])
    theta_e = theta_star / rho
    pi_e = jnp.hypot(pi_en, pi_ee)
    ml = theta_e / KAPPA / pi_e
    orbital_scale = pi_e + 1.0 / (ds * theta_e)
    rate_squared = (
        orbital_scale**3
        * ml
        * GRAVITATIONAL_CONSTANT
        / jnp.exp(theta[4]) ** 3
    )
    gamma_ratio = jnp.sqrt(1.0 + ratio1**2)
    gamma3 = jnp.sqrt(
        rate_squared / (gamma_ratio * (1.0 + ratio1**2 + ratio2**2))
    )
    gamma = gamma3 * jnp.asarray((ratio1, ratio2, 1.0), dtype=old.dtype)
    lc = jnp.asarray(
        (
            theta[0],
            jnp.exp(theta[1]),
            theta[2],
            rho,
            jnp.exp(theta[3]),
            jnp.exp(theta[4]),
            theta[6],
            pi_en,
            pi_ee,
            gamma[0],
            gamma[1],
            gamma[2],
        )
    )
    return {
        "orbit_raw": jnp.asarray((raw_ds, ratio1, ratio2)),
        "ds": ds,
        "rho": rho,
        "theta_e": theta_e,
        "pi_e": pi_e,
        "ml": ml,
        "orbital_scale": orbital_scale,
        "rate_squared": rate_squared,
        "gamma": gamma,
        "lc": lc,
    }


def test_adapter_matches_old_ds_gamma_and_gapmoe_interface():
    chart = _chart()
    adapter = _adapter(chart)
    new, theta, theta_star, pi_en, pi_ee = _inputs()
    old = chart.forward(new)
    expected = _reference_from_old(old, theta, theta_star, pi_en, pi_ee)
    state = adapter.decode_new(new, theta, theta_star, pi_en, pi_ee)

    for name in (
        "orbit_raw",
        "ds",
        "rho",
        "theta_e",
        "pi_e",
        "ml",
        "orbital_scale",
        "rate_squared",
        "gamma",
        "gapmoe_coordinates",
    ):
        actual = getattr(state, name)
        reference = expected["lc"] if name == "gapmoe_coordinates" else expected[name]
        np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(state.theta_star, theta_star, rtol=0.0, atol=0.0)
    assert float(state.gamma[2]) > 0.0


def test_adapter_gamma_jacobian_matches_independent_autodiff():
    chart = _chart()
    adapter = _adapter(chart)
    new, theta, theta_star, pi_en, pi_ee = _inputs()
    old = chart.forward(new)

    def reference_gamma(candidate):
        return _reference_from_old(candidate, theta, theta_star, pi_en, pi_ee)["gamma"]

    expected_jacobian = jax.jacfwd(reference_gamma)(old)
    actual_jacobian = adapter.gamma_jacobian_from_old(
        old, theta, theta_star, pi_en, pi_ee
    )
    np.testing.assert_allclose(actual_jacobian, expected_jacobian, rtol=2e-11, atol=2e-12)
    finite = np.empty((3, 3), dtype=float)
    step = 2.0e-6
    old_np = np.asarray(old)
    for column in range(3):
        plus = old_np.copy()
        minus = old_np.copy()
        plus[column] += step
        minus[column] -= step
        finite[:, column] = (
            np.asarray(
                adapter.gamma_from_old(plus, theta, theta_star, pi_en, pi_ee)
            )
            - np.asarray(
                adapter.gamma_from_old(minus, theta, theta_star, pi_en, pi_ee)
            )
        ) / (2.0 * step)
    np.testing.assert_allclose(actual_jacobian, finite, rtol=4e-7, atol=3e-9)
    sign, expected_logdet = np.linalg.slogdet(np.asarray(expected_jacobian))
    assert sign in (-1.0, 1.0)
    assert float(adapter.decode_old(old, theta, theta_star, pi_en, pi_ee).gamma_jacobian_sign) == sign
    np.testing.assert_allclose(
        adapter.log_abs_det_gamma_wrt_old(old, theta, theta_star, pi_en, pi_ee),
        expected_logdet,
        rtol=2e-12,
        atol=2e-12,
    )


def test_theta_star_scatter_is_preserved_and_not_deterministically_recomputed():
    chart = _chart()
    adapter = _adapter(chart)
    new, theta, _theta_star, pi_en, pi_ee = _inputs()
    theta_star = adapter.theta_star_from_log_scatter(
        jnp.log(0.004), 0.12, jnp.asarray(0.7)
    )
    state = adapter.decode_new(new, theta, theta_star, pi_en, pi_ee)
    assert float(state.theta_star) == pytest.approx(float(theta_star), rel=0.0, abs=0.0)
    assert float(state.gamma[0]) != pytest.approx(
        float(adapter.gamma_from_new(new, theta, 0.004, pi_en, pi_ee)[0])
    )
    metadata = adapter.metadata()
    assert metadata["theta_star"]["scatter_owner"] == "caller/model"
    assert metadata["theta_star"]["deterministic_flux_relation"] is False


def test_target_composition_has_chart_and_gamma_jacobians_once_and_gradient():
    chart = _chart()
    adapter = _adapter(chart)
    new, theta, theta_star, pi_en, pi_ee = _inputs()

    def physical_target(state):
        return (
            -0.5 * jnp.sum(state.gamma**2)
            + 0.17 * state.ds
            + 0.31 * jnp.log(state.theta_star)
            + 0.07 * state.gapmoe_coordinates[9]
        )

    target = adapter.compose_new_target(physical_target)
    value, gradient = jax.value_and_grad(
        lambda point: target(point, theta, theta_star, pi_en, pi_ee)
    )(new)
    state = adapter.decode_new(new, theta, theta_star, pi_en, pi_ee)
    expected = (
        physical_target(state)
        + state.log_abs_det_gamma_wrt_old
        + chart.log_abs_det_jacobian(new)
    )
    np.testing.assert_allclose(value, expected, rtol=2e-12, atol=2e-12)
    assert np.isfinite(np.asarray(gradient)).all()
    compiled_value = jax.jit(target)(new, theta, theta_star, pi_en, pi_ee)
    np.testing.assert_allclose(compiled_value, value, rtol=2e-12, atol=2e-12)

    # Independent old/new target statement: the physical part and the gamma
    # map are evaluated in the old block, then only the chart determinant is
    # added for the new chart.
    old = chart.forward(new)
    reference = _reference_from_old(old, theta, theta_star, pi_en, pi_ee)
    old_base = (
        -0.5 * jnp.sum(reference["gamma"] ** 2)
        + 0.17 * reference["ds"]
        + 0.31 * jnp.log(theta_star)
        + 0.07 * reference["lc"][9]
    )
    reference_logdet = jnp.linalg.slogdet(
        jax.jacfwd(
            lambda candidate: _reference_from_old(
                candidate, theta, theta_star, pi_en, pi_ee
            )["gamma"]
        )(old)
    )[1]
    np.testing.assert_allclose(
        value,
        old_base + reference_logdet + chart.log_abs_det_jacobian(new),
        rtol=2e-12,
        atol=2e-12,
    )


def test_hmc_complementary_jacobian_matches_old_lens_and_parallax_terms():
    chart = _chart()
    adapter = _adapter(chart)
    new, theta, theta_star, pi_en, pi_ee = _inputs()
    old = chart.forward(new)
    lens_scales = jnp.asarray((0.02, 0.012, 0.012, 0.12, 0.01, 0.06, 0.01))
    pi_scales = jnp.asarray((0.07, 1.0))
    gamma_logdet = adapter.log_abs_det_gamma_wrt_old(
        old, theta, theta_star, pi_en, pi_ee
    )
    actual = adapter.hmc_to_circular_log_abs_det_jacobian(
        old,
        theta,
        theta_star,
        pi_en,
        pi_ee,
        lens_scales,
        pi_scales,
    )
    rho = RHO_MAX * jax.nn.sigmoid(theta[5])
    reference = (
        jnp.log(jnp.abs(lens_scales[0]))
        + jnp.log(jnp.abs(lens_scales[2]))
        + jnp.log(jnp.abs(lens_scales[6]))
        + jnp.log(jnp.exp(theta[1]) * jnp.abs(lens_scales[1]))
        + jnp.log(jnp.exp(theta[3]) * jnp.abs(lens_scales[3]))
        + jnp.log(jnp.exp(theta[4]) * jnp.abs(lens_scales[4]))
        + jnp.log(rho * (1.0 - rho / RHO_MAX) * jnp.abs(lens_scales[5]))
        + jnp.sum(jnp.log(jnp.abs(pi_scales)))
        + gamma_logdet
    )
    np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=2e-12)


def test_gapmoe_physical_output_matches_interface_algebra_when_installed():
    gapmoe = pytest.importorskip("gapmoe")
    del gapmoe
    from gapmoe.param_types.param_type import ParamType

    chart = _chart()
    adapter = _adapter(chart)
    new, theta, theta_star, pi_en, pi_ee = _inputs()
    state = adapter.decode_new(new, theta, theta_star, pi_en, pi_ee)
    param_type = ParamType(
        lens="binary", parallax=True, orbital_motion="circular", distance="sample"
    )
    physical = adapter.map_to_physical(
        state,
        param_type,
        {"thS": theta_star, "vEarth": jnp.asarray((0.0, 0.0))},
    )
    physical = jnp.asarray(physical)
    t_e = jnp.exp(theta[1])
    q = jnp.exp(theta[3])
    s = jnp.exp(theta[4])
    gamma = state.gamma
    gamma_sq = jnp.sum(gamma**2)
    gamma_ratio = jnp.sqrt(1.0 + (gamma[0] / gamma[2]) ** 2)
    orbital_scale = jnp.cbrt(s**3 * gamma_sq * gamma_ratio / (state.ml * GRAVITATIONAL_CONSTANT))
    ds = 1.0 / ((orbital_scale - state.pi_e) * state.theta_e)
    dl = 1.0 / (state.theta_e * state.pi_e + 1.0 / ds)
    mu = state.theta_e / t_e * 365.25
    expected_physical = jnp.asarray(
        (state.ml, dl, ds, mu * pi_en / state.pi_e, mu * pi_ee / state.pi_e)
    )
    np.testing.assert_allclose(physical[:5], expected_physical, rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(ds, state.ds, rtol=2e-11, atol=2e-12)


def test_historical_metadata_is_explicit():
    chart = _chart()
    adapter = _adapter(chart)
    metadata = adapter.metadata()
    assert metadata["configuration"]["ds"]["lower"] == pytest.approx(0.1)
    assert metadata["configuration"]["ds"]["upper"] == pytest.approx(15.9)
    assert metadata["configuration"]["ds_raw_scale"] == pytest.approx(0.3)
    assert metadata["chart"]["old_ratio_center"] == [0.2, 1.0]
    assert metadata["chart"]["old_ratio_scales"] == [0.3, 0.3]
    assert metadata["gapmoe_interface"]["physical_jacobian_included"] is False
