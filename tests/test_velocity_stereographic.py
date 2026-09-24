"""Contract tests for the MB21333 velocity-direction orbit chart."""

from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import moasarc
from moasarc.parameterization import build_parameterization


def _chart(**kwargs):
    options = {
        "ds_bounds": (1.0, 10.0),
        "velocity_scales": (0.3, 0.5),
        "old_ratio_center": (0.2, 1.0),
        "old_ratio_scales": (0.3, 0.3),
        "lom_reference_epoch": 9488.0,
    }
    options.update(kwargs)
    return moasarc.VelocityStereographicOrbitChart(**options)


def test_velocity_chart_roundtrip_and_branch_geometry():
    chart = _chart()
    points = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.4, -0.2, 0.7],
            [-2.0, 1.5, -1.2],
        ],
        dtype=jnp.float64,
    )

    old = jax.vmap(chart.forward)(points)
    recovered = jax.vmap(chart.inverse)(old)
    np.testing.assert_allclose(recovered, points, rtol=2e-12, atol=2e-12)

    direction = jax.vmap(chart.direction_from_new)(points)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(direction), axis=1), 1.0, rtol=0.0, atol=2e-14
    )
    assert np.all(np.asarray(direction)[:, 2] > 0.0)
    assert np.isfinite(np.asarray(direction)).all()

    # tanh saturates in floating point; the implementation still keeps the
    # selected hemisphere open instead of returning an exactly zero n3.
    tail = _chart(velocity_scales=(100.0, 100.0))
    tail_direction = np.asarray(tail.direction_from_new(jnp.asarray([0.0, 1000.0, -1000.0])))
    assert tail_direction[2] > 0.0
    assert np.isfinite(tail_direction).all()


def test_velocity_chart_is_finite_at_origin_and_has_finite_gradient():
    chart = _chart()
    origin = jnp.zeros(3, dtype=jnp.float64)
    value, gradient = jax.value_and_grad(
        chart.compose_target(lambda old: -0.5 * jnp.sum(old * old))
    )(origin)
    assert np.isfinite(float(value))
    assert np.isfinite(np.asarray(gradient)).all()
    assert np.isfinite(float(chart.log_abs_det_jacobian(origin)))


def test_velocity_chart_jacobian_matches_independent_finite_difference():
    chart = _chart()
    point = np.asarray([0.37, -0.41, 0.22], dtype=float)
    analytic = np.asarray(chart.jacobian(jnp.asarray(point)))
    step = 2.0e-6
    finite = np.empty_like(analytic)
    for column in range(3):
        plus = point.copy()
        minus = point.copy()
        plus[column] += step
        minus[column] -= step
        finite[:, column] = (
            np.asarray(chart.forward(jnp.asarray(plus)))
            - np.asarray(chart.forward(jnp.asarray(minus)))
        ) / (2.0 * step)
    np.testing.assert_allclose(analytic, finite, rtol=3e-7, atol=3e-8)
    sign, logdet = np.linalg.slogdet(analytic)
    assert sign > 0.0
    np.testing.assert_allclose(
        float(chart.log_abs_det_jacobian(jnp.asarray(point))), logdet, rtol=1e-12
    )


def test_velocity_scales_are_part_of_the_jacobian_convention():
    point = jnp.zeros(3, dtype=jnp.float64)
    unit = _chart(velocity_scales=(1.0, 1.0))
    scaled = _chart(velocity_scales=(2.0, 3.0))
    # The two velocity coordinates contribute the expected determinant ratio;
    # DS_raw is carried unchanged and contributes one.
    difference = float(
        scaled.log_abs_det_jacobian(point) - unit.log_abs_det_jacobian(point)
    )
    assert difference == pytest.approx(np.log(6.0), rel=1e-11, abs=1e-11)


def test_target_equivalence_uses_old_wrt_new_jacobian_once():
    chart = _chart()

    def old_target(old):
        old = jnp.asarray(old)
        return -0.5 * jnp.sum(old * old) + 0.17 * old[0]

    new_target = chart.compose_target(old_target)
    points = jnp.asarray(
        [[-1.0, 0.1, -0.3], [0.0, 0.0, 0.0], [0.7, 0.4, -0.8]],
        dtype=jnp.float64,
    )
    for point in points:
        old = chart.forward(point)
        residual = new_target(point) - old_target(old) - chart.log_abs_det_jacobian(point)
        assert float(residual) == pytest.approx(0.0, abs=1e-12)


def test_ds_configuration_is_separate_from_chart_jacobian():
    chart = _chart()
    assert float(chart.ds_from_raw(0.0)) == pytest.approx(5.5)
    assert chart.raw_from_ds(5.5) == pytest.approx(0.0)
    assert chart.metadata()["ds_jacobian_included"] is False
    assert chart.metadata()["ds"]["jacobian_included_in_orbit_chart"] is False
    assert chart.metadata()["lom_reference_epoch"] == pytest.approx(9488.0)


def test_coordinate_order_can_be_explicitly_permuted():
    chart = _chart(
        coordinate_order=("z_v2", "DS_raw", "z_v1"),
        old_coordinate_order=(
            "gamma2_over_gamma3",
            "DS_raw",
            "gamma1_over_gamma3",
        ),
    )
    canonical = jnp.asarray([0.4, -0.2, 0.7], dtype=jnp.float64)
    supplied = canonical[jnp.asarray([2, 0, 1])]
    old = chart.forward(supplied)
    recovered = chart.inverse(old)
    np.testing.assert_allclose(recovered, supplied, rtol=2e-12, atol=2e-12)
    metadata = chart.metadata()
    assert metadata["coordinate_order"] == ["z_v2", "DS_raw", "z_v1"]
    assert metadata["old_coordinate_order"][0] == "gamma2_over_gamma3"


def test_parameterization_api_keeps_q_reserved_and_adds_velocity_chart():
    chart = _chart()
    parameters = tuple(
        SimpleNamespace(name=name, prior=moasarc.Flat())
        for name in chart.old_coordinate_order
    )
    config = moasarc.ParameterizationConfig(
        orbit=moasarc.VELOCITY_STEREOGRAPHIC,
        orbit_chart=chart,
    )
    plan = build_parameterization(parameters, config=config)
    assert plan.coordinate_names == chart.coordinate_order
    assert plan.physical_names == chart.old_coordinate_order
    decoded, logdet = plan.decode(jnp.asarray([0.4, -0.2, 0.7]))
    expected = chart.forward(jnp.asarray([0.4, -0.2, 0.7]))
    np.testing.assert_allclose(
        [decoded[name] for name in chart.old_coordinate_order], expected
    )
    np.testing.assert_allclose(logdet, chart.log_abs_det_jacobian(jnp.asarray([0.4, -0.2, 0.7])))
    with pytest.raises(NotImplementedError, match="q chart"):
        build_parameterization(
            parameters,
            config=moasarc.ParameterizationConfig(orbit="q"),
        )


def test_compiled_target_accepts_the_velocity_chart_block():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    for name in ("DS_raw", "gamma1_over_gamma3", "gamma2_over_gamma3"):
        model.prior(name, moasarc.Flat())
    chart = _chart()
    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(
            orbit=moasarc.VELOCITY_STEREOGRAPHIC,
            orbit_chart=chart,
        ),
        jit=False,
    )
    value, gradient = target.value_and_grad(target.initial_position)
    assert np.isfinite(float(value))
    assert np.isfinite(np.asarray(gradient)).all()
    assert target.coordinate_names == chart.coordinate_order
    assert target.metadata()["parameterization"]["orbit_chart"]["name"] == chart.name


def test_metadata_contains_provenance_and_jacobian_convention():
    metadata = _chart().metadata()
    assert metadata["name"] == "velocity_stereographic"
    assert metadata["jacobian_convention"] == "log|det d(old_coordinates)/d(new_coordinates)|"
    assert set(metadata["provenance"]) == {"package", "version", "commit"}
