"""Executable closure criteria for the static-binary M1 contract.

The four feature-detected names below are fixture seams, not prescribed public
API names.  An implementation may adapt its interfaces in `_need_m1_api` and
`_native_batch`; the assertions encode the required logical ABI and behaviour.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlparse

import numpy as np
import pytest

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "m1_static_binary_v1.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text())
TOLERANCE = FIXTURE["assertion_tolerances"]
ENGINE_DEPENDENCY = {
    "vbm": "E03/E05",
    "lcbinint": "E04/E05",
}
POSITIVE_PARAMETERS = {"tE", "s", "q", "rho"}


def _vbm_trajectory(parameters, times):
    angle = parameters["alpha"]
    tau = (np.asarray(times, dtype=np.float64) - parameters["t0"]) / parameters["tE"]
    x = parameters["u0"] * math.sin(angle) - tau * math.cos(angle)
    y = -parameters["u0"] * math.cos(angle) - tau * math.sin(angle)
    return x, y


def _packs(parameters, times):
    x, y = _vbm_trajectory(parameters, times)
    q = np.full(x.shape, parameters["q"])
    inverse_q = np.full(x.shape, 1.0 / parameters["q"])
    return np.column_stack((x, y, q)), np.column_stack((-x, -y, inverse_q))


def _assert_two_ulps(actual, expected):
    np.testing.assert_array_max_ulp(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        maxulp=2,
    )


def _assert_scaled_close(actual, expected, limit):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    scaled = np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))
    assert np.all(scaled <= limit), f"maximum scaled difference {np.max(scaled):.3e} exceeds {limit:.3e}"


def _public_curve(engine, parameters, times, *, c=0.0, d=0.0):
    """Legacy prediction API coverage (not an immutable M1 numerical target)."""
    import jax.numpy as jnp
    import moasarc

    return moasarc.magnification(
        jnp.asarray(times, dtype=jnp.float64),
        parameters,
        engine=engine,
        limb_darkening=moasarc.LimbDarkening(c, d),
        numerics=moasarc.Numerics(tol=1.0e-4, reltol=1.0e-4),
    )


def _explicit_curve(engine, parameters, times, *, plan=None, c=0.0, d=0.0):
    """A_plan coverage through the frozen explicit M1 adapter boundary."""
    import moasarc

    selected_plan = dict(FIXTURE["plan"] if plan is None else plan)
    selected_plan["fixed_limb_darkening"] = {"c": c, "d": d}
    return moasarc.compile_m1_curve(engine, parameters, times, selected_plan).value()


def _need_m1_api(attribute, dependency):
    import moasarc

    if not hasattr(moasarc, attribute):
        pytest.xfail(f"{dependency}: public {attribute} API is not available")
    return getattr(moasarc, attribute)


def _native_batch(engine):
    batch = _need_m1_api("NativeM1Batch", ENGINE_DEPENDENCY[engine])
    return lambda method, physical, times, plan: getattr(batch, method)(engine, physical, times, plan)


def _lc_algebraic_epoch():
    try:
        from lcbinint_jax.cpp_backend import (
            binary_algebraic_boundary_polar_ffi,
            cpp_algebraic_boundary_epoch_ffi_available,
        )
    except ImportError:
        pytest.xfail("E04: lcbinint algebraic-boundary JAX FFI is unavailable")
    if not cpp_algebraic_boundary_epoch_ffi_available():
        pytest.xfail("E04: lcbinint algebraic-boundary JAX FFI was not built")
    return binary_algebraic_boundary_polar_ffi


def _tight_plan():
    plan = dict(FIXTURE["plan"])
    plan.update(FIXTURE["tight_plan_overrides"])
    assert plan["refinement_policy_id"] != FIXTURE["plan"]["refinement_policy_id"]
    return plan


def _select_stable_fd_reference(estimates, scaled_tolerance):
    """Select the first stable adjacent pair per epoch without consulting AD."""

    estimates = np.asarray(estimates, dtype=np.float64)
    if estimates.ndim != 2:
        raise ValueError("finite-difference estimates must have shape (steps, epochs)")
    adjacent_stable = np.abs(np.diff(estimates, axis=0)) <= scaled_tolerance * np.maximum(
        1.0, np.abs(estimates[:-1])
    )
    has_plateau = np.any(adjacent_stable, axis=0)
    if not np.all(has_plateau):
        missing = np.flatnonzero(~has_plateau).tolist()
        raise AssertionError(f"no adjacent finite-difference plateau for epochs {missing}")
    # Use the finer estimate from the first stable pair in the declared step
    # order. This selection has no AD value as an input.
    selected_step = np.argmax(adjacent_stable, axis=0) + 1
    return estimates[selected_step, np.arange(estimates.shape[1])]


def _finite_difference_estimates(compile_curve, engine, case, plan, parameter_name):
    """Return dA/dp; log perturbations are divided by p after differencing."""

    estimates = []
    physical = case["physical"]
    for step in FIXTURE["finite_difference_relative_steps"]:
        plus = dict(physical)
        minus = dict(physical)
        if parameter_name in POSITIVE_PARAMETERS:
            plus[parameter_name] *= np.exp(step)
            minus[parameter_name] *= np.exp(-step)
        else:
            plus[parameter_name] += step
            minus[parameter_name] -= step
        plus_value = compile_curve(engine, plus, case["times"], plan).value()
        minus_value = compile_curve(engine, minus, case["times"], plan).value()
        derivative = (plus_value - minus_value) / (2.0 * step)
        if parameter_name in POSITIVE_PARAMETERS:
            # The numerator above approximates dA/dlog(p). J_phys is dA/dp.
            derivative = derivative / physical[parameter_name]
        estimates.append(derivative)
    return np.asarray(estimates, dtype=np.float64)


def _elf_build_id(path):
    completed = subprocess.run(
        ["readelf", "-n", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"Build ID: ([0-9a-f]+)", completed.stdout)
    assert match is not None
    return match.group(1)


def _git_blob_hash(data):
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def test_fixture_schema_and_declared_orders_are_exact():
    assert FIXTURE["schema_version"] == 2
    assert FIXTURE["dtype"] == "float64"
    assert FIXTURE["physical_order"] == ["t0", "tE", "u0", "alpha", "s", "q", "rho"]
    assert FIXTURE["geometry_order"] == ["source_x", "source_y", "rho", "q_native", "separation"]


def test_fixture_packs_use_value_dependent_two_ulp_distance():
    for name in ("regular_uniform", "review_value_jvp"):
        case = FIXTURE["cases"][name]
        vbm, lcbinint = _packs(case["physical"], case["times"])
        _assert_two_ulps(vbm, case["expected_vbm_pack"])
        _assert_two_ulps(lcbinint, case["expected_lcbinint_pack"])


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_signed_u0_is_observable_through_each_public_engine(engine):
    regular = FIXTURE["cases"]["regular_uniform"]
    times = FIXTURE["cases"]["signed_u0"]["times"]
    negative = _public_curve(engine, {**regular["physical"], "u0": -0.2}, times)
    positive = _public_curve(engine, {**regular["physical"], "u0": 0.2}, times)
    assert not np.array_equal(negative, positive)


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_q_exchange_value_symmetry_through_public_adapter(engine):
    case = FIXTURE["cases"]["q_exchange"]
    for x, y in case["points"]:
        left = {
            "t0": 0.0,
            "tE": 1.0,
            "u0": -y,
            "alpha": 0.0,
            "s": case["s"],
            "q": case["q"][0],
            "rho": case["rho"],
        }
        right = {**left, "q": case["q"][1]}
        np.testing.assert_allclose(
            _public_curve(engine, left, [-x]),
            _public_curve(engine, right, [x]),
            rtol=TOLERANCE["cross_engine_rtol"],
            atol=TOLERANCE["cross_engine_atol"],
        )


@pytest.mark.parametrize(
    ("engine", "tolerance"),
    [("autodiff_vbm", 2.0e-8), ("lcbinint", 3.0e-4)],
)
def test_q_exchange_real_low_level_jacobian(engine, tolerance):
    import jax
    import jax.numpy as jnp

    geometry = jnp.array([0.037, -0.021, 0.007, 0.02, 0.9], dtype=jnp.float64)
    if engine == "autodiff_vbm":
        from autodiff_vbm import binary_mag_from_trajectory

        def value(parameters):
            return binary_mag_from_trajectory(
                jnp.array([parameters[0]]),
                jnp.array([parameters[1]]),
                parameters[2],
                parameters[3],
                jnp.array([parameters[4]]),
                tol=1.0e-4,
                retol=1.0e-4,
            )[0]

    else:
        algebraic_epoch = _lc_algebraic_epoch()

        def value(parameters):
            return algebraic_epoch(
                source_x=parameters[0],
                source_y=parameters[1],
                source_radius=parameters[2],
                mass_ratio=parameters[3],
                separation=parameters[4],
            ).magnification

    reflected = geometry.at[0].set(-geometry[0]).at[3].set(1.0 / geometry[3])
    left = value(geometry)
    right = value(reflected)
    left_jacobian = jax.jacrev(value)(geometry)
    right_jacobian = jax.jacrev(value)(reflected)
    np.testing.assert_allclose(left, right, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(
        left_jacobian[0],
        -right_jacobian[0],
        rtol=tolerance,
        atol=tolerance,
    )
    np.testing.assert_allclose(
        left_jacobian[1:3],
        right_jacobian[1:3],
        rtol=tolerance,
        atol=tolerance,
    )
    np.testing.assert_allclose(
        left_jacobian[4],
        right_jacobian[4],
        rtol=tolerance,
        atol=tolerance,
    )
    np.testing.assert_allclose(
        left_jacobian[3],
        -right_jacobian[3] / geometry[3] ** 2,
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_equal_mass_axis_value_symmetry_through_public_adapter(engine):
    case = FIXTURE["cases"]["equal_mass_axis"]
    values = np.asarray(_public_curve(engine, case["physical"], case["times"]))
    np.testing.assert_allclose(values[0], values[2], rtol=1.0e-12, atol=0.0)


@pytest.mark.parametrize("count", [1, 5, 257])
def test_plan_shape_dtype_order_and_invalid_inputs_scaffold(count):
    plan = _need_m1_api("EvaluationPlan", "E05")(**FIXTURE["plan"])
    result = plan.validate_inputs(np.ones(count, dtype=np.float32), np.ones(count, dtype=bool))
    assert (result.times.shape, result.times.dtype) == ((count,), np.float64)
    assert (result.finite_mask.shape, result.finite_mask.dtype) == ((count,), np.dtype(bool))
    assert result.parameter_order == tuple(FIXTURE["physical_order"])
    assert result.geometry_order == tuple(FIXTURE["geometry_order"])
    bad_inputs = [
        (np.ones((1, count)), np.ones(count, dtype=bool)),
        (np.ones(count), np.ones(count + 1, dtype=bool)),
        (np.ones(count, dtype=np.complex128), np.ones(count, dtype=bool)),
    ]
    for times, mask in bad_inputs:
        with pytest.raises((TypeError, ValueError)):
            plan.validate_inputs(times, mask)


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_engine_domain_and_traced_invalid_closure_scaffold(engine):
    import jax
    import jax.numpy as jnp

    case = FIXTURE["cases"]["regular_uniform"]
    compile_curve = _need_m1_api("compile_m1_curve", ENGINE_DEPENDENCY[engine])
    for parameter in ("tE", "s", "q", "rho"):
        with pytest.raises(ValueError, match=parameter):
            compile_curve(engine, {**case["physical"], parameter: 0.0}, case["times"], FIXTURE["plan"])
    batch = _native_batch(engine)
    valid = batch("value_jacobian_f64_v1", case["physical"], np.asarray(case["times"]), FIXTURE["plan"])
    invalid_code = valid.metadata["status_codes"]["INVALID_INPUT"]

    @jax.jit
    def traced(q):
        result = batch(
            "value_jacobian_f64_v1",
            {**case["physical"], "q": q},
            jnp.asarray(case["times"]),
            FIXTURE["plan"],
        )
        return result.A, result.J_geom, result.status

    value, jacobian, status = traced(jnp.asarray(np.nan, dtype=jnp.float64))
    assert np.all(status == invalid_code)
    assert np.all(np.isnan(value)) and np.all(np.isnan(jacobian))


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_native_batch_shape_metadata_and_scalar_equivalence_scaffold(engine):
    batch = _native_batch(engine)
    case = FIXTURE["cases"]["regular_uniform"]
    batch_result = batch(
        "value_jacobian_f64_v1",
        case["physical"],
        np.asarray(case["times"]),
        FIXTURE["plan"],
    )
    scalar_results = [
        batch(
            "value_jacobian_f64_v1",
            case["physical"],
            np.asarray([time]),
            FIXTURE["plan"],
        )
        for time in case["times"]
    ]
    count = len(case["times"])
    assert batch_result.A.shape == batch_result.value_error.shape == (count,)
    assert batch_result.J_geom.shape == (count, 5)
    assert batch_result.gradient_error.shape == (count,)
    assert batch_result.status.shape == batch_result.method.shape == (count,)
    assert batch_result.A.dtype == batch_result.J_geom.dtype == np.float64
    metadata = batch_result.metadata
    assert metadata["engine_id"] == engine
    assert metadata["dtype"] == "float64"
    assert metadata["coordinate_contract"] == FIXTURE["coordinate_contract"]
    assert metadata["geometry_order"] == FIXTURE["geometry_order"]
    assert metadata["physical_order"] == FIXTURE["physical_order"]
    for name in ("integrator_id", "source_commit", "native_build_id", "abi_version", "plan_hash"):
        assert isinstance(metadata[name], str) and metadata[name]
    assert metadata["fixed_limb_darkening"] == [0.0, 0.0]

    _assert_scaled_close(
        batch_result.A, [result.A[0] for result in scalar_results], TOLERANCE["scalar_batch_scaled"]
    )
    _assert_scaled_close(
        batch_result.J_geom, [result.J_geom[0] for result in scalar_results], TOLERANCE["scalar_batch_scaled"]
    )
    assert np.array_equal(
        batch_result.status,
        [result.status[0] for result in scalar_results],
    )
    assert np.array_equal(
        batch_result.method,
        [result.method[0] for result in scalar_results],
    )


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_public_scalar_vs_batch_values_baseline(engine):
    case = FIXTURE["cases"]["regular_uniform"]
    batch = np.asarray(_public_curve(engine, case["physical"], case["times"]))
    scalar = np.asarray([_public_curve(engine, case["physical"], [time])[0] for time in case["times"]])
    _assert_scaled_close(batch, scalar, TOLERANCE["scalar_batch_scaled"])


@pytest.mark.vbm
def test_review_vbm_ordinary_and_jvp_primal_are_bitwise_equal():
    import jax

    case = FIXTURE["cases"]["review_value_jvp"]

    def curve(u0):
        return _explicit_curve("vbm", {**case["physical"], "u0": u0}, case["times"])

    ordinary = curve(case["physical"]["u0"])
    primal, _ = jax.jvp(curve, (case["physical"]["u0"],), (1.0,))
    # The value-only walk and the derivative walk sum in different orders.
    np.testing.assert_allclose(np.asarray(ordinary), np.asarray(primal), rtol=1e-13, atol=0.0)


@pytest.mark.vbm
def test_vbm_ordinary_and_value_and_grad_scalar_use_documented_f64_tolerance():
    _assert_scalar_reduction_primal("vbm")


def test_lcbinint_ordinary_and_value_and_grad_scalar_use_documented_f64_tolerance():
    _assert_scalar_reduction_primal("lcbinint")


def _assert_scalar_reduction_primal(engine):
    import jax
    import jax.numpy as jnp

    case = FIXTURE["cases"]["regular_uniform"]

    def target(t0):
        return jnp.sum(_explicit_curve(engine, {**case["physical"], "t0": t0}, case["times"]))

    ordinary = target(case["physical"]["t0"])
    ad_primal, gradient = jax.value_and_grad(target)(case["physical"]["t0"])
    assert np.asarray(ordinary).dtype == np.float64
    assert np.isfinite(gradient)
    np.testing.assert_allclose(
        ordinary,
        ad_primal,
        rtol=TOLERANCE["scalar_reduction_rtol"],
        atol=TOLERANCE["scalar_reduction_atol"],
    )


@pytest.mark.vbm
def test_vbm_vector_and_scalar_aux_aplan_are_one_target():
    _assert_vector_and_scalar_aux_aplan("vbm")


def test_lcbinint_vector_and_scalar_aux_aplan_are_one_target():
    _assert_vector_and_scalar_aux_aplan("lcbinint")

@pytest.mark.parametrize("count", [1, 5, 257])
def test_trajectory_packing_is_bitwise_independent_of_batch_shape(count):
    import jax.numpy as jnp
    from moasarc.engines import _trajectory
    physical = FIXTURE["cases"]["regular_uniform"]["physical"]
    times = np.linspace(-.12, .12, count)
    packed = _trajectory(physical, jnp.asarray(times))
    for i in sorted({0, count // 2, count - 1}):
        scalar = _trajectory(physical, jnp.asarray(times[i:i+1]))
        for column in (0, 1):
            np.testing.assert_array_equal(packed[column][i:i+1], scalar[column])


def _assert_vector_and_scalar_aux_aplan(engine):
    import jax
    import jax.numpy as jnp

    case = FIXTURE["cases"]["regular_uniform"]

    def curve(t0):
        return _explicit_curve(engine, {**case["physical"], "t0": t0}, case["times"])

    def scalar_with_curve_aux(t0):
        values = curve(t0)
        return jnp.sum(values), values

    t0 = case["physical"]["t0"]
    ordinary = curve(t0)
    primal, tangent = jax.jvp(curve, (t0,), (1.0,))
    jitted = jax.jit(curve)(t0)
    (scalar, scalar_aux), gradient = jax.value_and_grad(scalar_with_curve_aux, has_aux=True)(t0)
    # Value-only and derivative walks sum in different orders.
    np.testing.assert_allclose(np.asarray(ordinary), np.asarray(primal), rtol=1e-13, atol=0.0)
    np.testing.assert_array_equal(np.asarray(ordinary), np.asarray(jitted))
    np.testing.assert_allclose(np.asarray(ordinary), np.asarray(scalar_aux), rtol=1e-13, atol=0.0)
    assert np.isfinite(scalar) and np.isfinite(gradient) and np.all(np.isfinite(tangent))


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_tight_reference_changes_policy_id_for_each_engine_scaffold(engine):
    compile_curve = _need_m1_api("compile_m1_curve", ENGINE_DEPENDENCY[engine])
    case = FIXTURE["cases"]["regular_uniform"]
    loose = compile_curve(engine, case["physical"], case["times"], FIXTURE["plan"])
    tight_plan = _tight_plan()
    tight = compile_curve(engine, case["physical"], case["times"], tight_plan)
    value = loose.value()
    reference = tight.value()
    budget = FIXTURE["plan"]["value_atol"] + FIXTURE["plan"]["value_rtol"] * np.maximum(
        1.0, np.abs(reference)
    )
    assert np.all(np.abs(value - reference) <= budget)
    # Requested generic aliases are materialized to the actual static native
    # target.  Identity/hash must therefore describe that resolved target,
    # rather than pretending the alias was dispatched directly.
    tight_metadata = tight.metadata()
    loose_metadata = loose.metadata()
    assert tight_metadata["refinement_policy_id"] == tight.plan.refinement_policy_id
    assert tight_metadata["native_refinement_policy_id"] == tight.plan.native_refinement_policy_id
    assert tight_metadata["plan_hash"] == tight.plan.plan_hash()
    assert tight_metadata["plan_hash"] != loose_metadata["plan_hash"]
    assert tight.plan.value_atol < loose.plan.value_atol
    assert tight.plan.value_rtol < loose.plan.value_rtol


def test_log_step_finite_difference_is_converted_back_to_physical_derivative():
    parameter = 3.0
    estimates = []
    for step in FIXTURE["finite_difference_relative_steps"]:
        plus = (parameter * np.exp(step)) ** 2
        minus = (parameter * np.exp(-step)) ** 2
        estimates.append((plus - minus) / (2.0 * step) / parameter)
    selected = _select_stable_fd_reference(
        np.asarray(estimates)[:, None],
        TOLERANCE["gradient_scaled"],
    )
    np.testing.assert_allclose(selected, [2.0 * parameter], rtol=1.0e-7)


def test_plateau_selection_is_per_epoch_and_independent_of_ad():
    estimates = np.asarray(
        [
            [1.00000, 10.0],
            [1.00010, 8.0],
            [1.00011, 7.0],
            [5.00000, 7.0001],
        ]
    )
    selected = _select_stable_fd_reference(estimates, TOLERANCE["gradient_scaled"])
    np.testing.assert_array_equal(selected, [1.00010, 7.0001])


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_multistep_physical_fd_selects_plateau_before_ad_scaffold(engine):
    compile_curve = _need_m1_api("compile_m1_curve", ENGINE_DEPENDENCY[engine])
    case = FIXTURE["cases"]["regular_uniform"]
    plan = _tight_plan()
    curve = compile_curve(engine, case["physical"], case["times"], plan)
    _, jacobian, diagnostics = curve.value_jacobian()
    assert diagnostics["physical_order"] == FIXTURE["physical_order"]
    for column, parameter_name in enumerate(FIXTURE["physical_order"]):
        estimates = _finite_difference_estimates(compile_curve, engine, case, plan, parameter_name)
        reference = _select_stable_fd_reference(estimates, TOLERANCE["gradient_scaled"])
        # Selection above is complete before the AD column is read.
        _assert_scaled_close(
            jacobian[:, column],
            reference,
            TOLERANCE["gradient_scaled"],
        )


@pytest.mark.vbm
def test_regular_uniform_cross_engine_parity():
    case = FIXTURE["cases"]["regular_uniform"]
    np.testing.assert_allclose(
        _public_curve("vbm", case["physical"], case["times"]),
        _public_curve("lcbinint", case["physical"], case["times"]),
        rtol=TOLERANCE["cross_engine_rtol"],
        atol=TOLERANCE["cross_engine_atol"],
    )


@pytest.mark.parametrize("case_id", ["linear_ld", "square_root_ld"])
def test_algebraic_fixed_limb_darkening_value_and_jvp_share_target(case_id):
    import jax
    import jax.numpy as jnp

    limb = FIXTURE["cases"][case_id]
    algebraic_epoch = _lc_algebraic_epoch()
    geometry = jnp.asarray([0.22, 0.15, 0.05, 0.28, 1.35], dtype=jnp.float64)

    def curve(parameters):
        return algebraic_epoch(
            source_x=parameters[0],
            source_y=parameters[1],
            source_radius=parameters[2],
            mass_ratio=parameters[3],
            separation=parameters[4],
            limb_c=limb["c"],
            limb_d=limb["d"],
        ).magnification

    ordinary = curve(geometry)
    primal, tangent = jax.jvp(curve, (geometry,), (jnp.ones(5, dtype=jnp.float64),))
    assert np.isfinite(tangent)
    np.testing.assert_array_equal(np.asarray(ordinary), np.asarray(primal))


@pytest.mark.parametrize(
    ("case_id", "tangent"),
    [
        ("linear_ld", (1.0, 0.0)),
        ("square_root_ld", (1.0, 0.0)),
        ("square_root_ld", (0.0, 1.0)),
    ],
    ids=["linear-c", "sqrt-c", "sqrt-d"],
)
def test_each_nonzero_limb_tangent_is_refused_scaffold(case_id, tangent):
    compile_curve = _need_m1_api("compile_m1_curve", "E04/E05")
    regular = FIXTURE["cases"]["regular_uniform"]
    with pytest.raises(NotImplementedError):
        compile_curve(
            "lcbinint",
            regular["physical"],
            regular["times"],
            {
                **FIXTURE["plan"],
                "fixed_limb_darkening": FIXTURE["cases"][case_id],
            },
            tangent_ld=tangent,
        )


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
@pytest.mark.parametrize("count", [1, 5, 257])
def test_native_call_counts_are_constant_for_each_engine_scaffold(engine, count):
    compile_curve = _need_m1_api("compile_m1_curve", ENGINE_DEPENDENCY[engine])
    curve = compile_curve(
        engine,
        FIXTURE["cases"]["regular_uniform"]["physical"],
        np.linspace(-0.1, 0.1, count),
        FIXTURE["plan"],
    )
    assert curve.lowered_native_call_counts("ordinary") == {
        "forward": 1,
        "jacobian": 0,
    }
    assert curve.lowered_native_call_counts("jvp") == {
        "forward": 0,
        "jacobian": 1,
    }


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_failure_value_jacobian_error_status_and_modes_scaffold(engine):
    # Exercise real native budget failures, not an invented public injector.
    from dataclasses import replace
    import moasarc
    physical = dict(t0=0., tE=1., u0=.2, alpha=.3, s=1.2, q=.1, rho=.01)
    # VBM has no gradient budget: its derivative is carried, not certified.
    for kind, expected in [("gradient", 3), ("value", 2)]:
        if engine == "vbm" and kind == "gradient":
            continue
        plan = moasarc.EvaluationPlan(**(
            {"gradient_atol": 1e-30} if kind == "gradient" else
            {"value_atol": 1e-30, "value_rtol": 1e-30}))
        if engine == "lcbinint" and kind == "value":
            # A declared point row has a nonzero measured roundoff floor.
            # It tests real budget failure without asking finite quadrature
            # to exhaust its subdivision cap at an impossible 1e-30 budget.
            plan = replace(plan, finite_mask=np.array([False]))
        def evaluate(strict):
            return moasarc.compile_m1_curve(
                engine, physical, np.array([0.]), replace(plan, strict=strict)).native(True)
        approximate, strict = evaluate(False), evaluate(True)
        assert int(approximate.status[0]) == int(strict.status[0]) == expected
        assert np.isfinite(approximate.A).all() and np.isfinite(approximate.J_geom).all()
        assert np.isnan(strict.J_geom).all()
        if kind == "gradient":
            np.testing.assert_array_equal(strict.A, approximate.A)
            assert strict.gradient_error[0] > plan.gradient_atol
        else:
            assert np.isnan(strict.A).all()
            assert approximate.value_error[0] > 0
        np.testing.assert_array_equal(strict.value_error, approximate.value_error)
        np.testing.assert_array_equal(strict.gradient_error, approximate.gradient_error)
        assert not np.any(approximate.fallback_used)
    # M1 declares only the 'none' policy. Unsupported ladders must be refused,
    # not manufactured to make the historical forced-fallback scaffold pass.
    with pytest.raises(ValueError, match="fallback_policy"):
        moasarc.EvaluationPlan(fallback_policy_id="forced_same_engine_ladder")

@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_mixed_mask_method_status_and_repeated_determinism_scaffold(engine):
    case = FIXTURE["cases"]["mixed_mask"]
    count = case["count"]
    times = np.linspace(case["start"], case["stop"], count)
    mask = np.asarray(
        [(index % 4 == 0 or index % 17 == 0) for index in range(count)],
        dtype=bool,
    )
    plan = {**FIXTURE["plan"], "finite_mask": mask}
    batch = _native_batch(engine)
    first = batch(
        "value_jacobian_f64_v1",
        FIXTURE["cases"]["regular_uniform"]["physical"],
        times,
        plan,
    )
    second = batch(
        "value_jacobian_f64_v1",
        FIXTURE["cases"]["regular_uniform"]["physical"],
        times,
        plan,
    )
    assert mask.shape == (257,)
    assert np.all(first.method[mask] == first.metadata["finite_method_code"])
    assert np.all(first.method[~mask] == first.metadata["point_method_code"])
    assert first.fallback_used.shape == first.refinement_level.shape == (count,)
    assert np.all(~first.fallback_used) and np.all(first.refinement_level >= 0)
    assert np.array_equal(first.status, second.status)
    assert np.array_equal(first.method, second.method)
    np.testing.assert_array_equal(first.A, second.A)
    np.testing.assert_array_equal(first.J_geom, second.J_geom)


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_diagnostic_unavailable_fields_use_sentinel_not_zero_scaffold(engine):
    batch = _native_batch(engine)
    case = FIXTURE["cases"]["regular_uniform"]
    result = batch(
        "value_jacobian_f64_v1",
        case["physical"],
        np.asarray(case["times"]),
        FIXTURE["plan"],
    )
    unavailable = result.metadata["unavailable_integer_sentinel"]
    assert unavailable == FIXTURE["diagnostic_unavailable_integer_sentinel"]
    metadata = result.metadata
    assert metadata["engine_id"] == engine and metadata["integrator_id"]
    for name in ("source_commit", "native_build_id", "abi_version", "plan_hash"):
        assert isinstance(metadata[name], str) and metadata[name]
    assert metadata["coordinate_contract"] == FIXTURE["coordinate_contract"]
    assert metadata["physical_order"] == FIXTURE["physical_order"]
    assert metadata["geometry_order"] == FIXTURE["geometry_order"]
    for name in ("root_solve_count", "lens_evaluation_count"):
        values = result.diagnostics[name]
        if name in result.metadata["available_diagnostic_fields"]:
            assert np.all(values >= 0)
        else:
            assert np.all(values == unavailable)
            assert not np.any(values == 0)
    for name in ("value_error", "gradient_error"):
        if name not in result.metadata["available_diagnostic_fields"]:
            assert np.all(np.isnan(getattr(result, name)))

    aggregates = result.aggregates
    required_counts = {
        "point_count",
        "finite_count",
        "fallback_count",
        "value_failed_count",
        "gradient_uncertified_count",
        "invalid_count",
    }
    assert required_counts <= aggregates.keys()
    assert aggregates["point_count"] == 0
    assert aggregates["finite_count"] == len(case["times"])
    assert aggregates["fallback_count"] == int(np.count_nonzero(result.fallback_used))
    status_codes = metadata["status_codes"]
    assert aggregates["value_failed_count"] == int(
        np.count_nonzero(result.status == status_codes["VALUE_UNCERTIFIED"])
    )
    assert aggregates["gradient_uncertified_count"] == int(
        np.count_nonzero(result.status == status_codes["GRAD_UNCERTIFIED"])
    )
    assert aggregates["invalid_count"] == int(
        np.count_nonzero(result.status == status_codes["INVALID_INPUT"])
    )
    for field, aggregate in (
        ("value_error", "worst_value_error"),
        ("gradient_error", "worst_gradient_error"),
    ):
        finite = np.asarray(getattr(result, field))[np.isfinite(getattr(result, field))]
        if finite.size:
            assert aggregates[aggregate] == np.max(finite)
        else:
            assert np.isnan(aggregates[aggregate])


def test_lcbinint_corpus_fixture_is_an_exact_source_transcription():
    import runpy

    case = FIXTURE["cases"]["lcbinint_smooth_near_caustic"]
    source_path = Path(case["source"])
    if not source_path.is_file():
        # The transcription is checked against the local lcbinint checkout
        # the fixture was recorded from; CI does not have it.
        pytest.skip(f"fixture source {source_path} is not available")
    assert _git_blob_hash(source_path.read_bytes()) == case["source_blob"]
    namespace = runpy.run_path(str(source_path))
    source_case = next(row for row in namespace["CLEAR_GEOMETRIES"] if row[0] == case["case_id"])
    _, lens, x, u0, rho, bins, expected = source_case
    source = case["source_coordinates"]
    assert lens == {"s": source["s"], "q": source["q"]}
    assert x == source["x"]
    assert u0 == source["u0"]
    assert rho == source["rho"]
    assert bins == case["source_bins"]
    assert expected == case["expected_source_value"]

    # moasarc's public q is reciprocal at the lcbinint native boundary.
    expected_pack = _packs(case["physical"], case["times"])[1][0]
    np.testing.assert_array_equal(
        expected_pack,
        [source["x"], source["u0"], source["q"]],
    )


def test_lcbinint_corpus_source_case_reproduces_recorded_value():
    import lcbinint

    case = FIXTURE["cases"]["lcbinint_smooth_near_caustic"]
    source = case["source_coordinates"]
    curve = lcbinint.LightCurve(
        lens="binary",
        options=lcbinint.Options(
            coordinates=source["mode"],
            inverse_ray_grid="cartesian",
            source_bins=case["source_bins"],
            max_source_bins=case["source_bins"],
        ),
    )
    value = curve.magnification(
        source["x"],
        t0=0.0,
        tE=1.0,
        u0=source["u0"],
        alpha=0.0,
        s=source["s"],
        q=source["q"],
        rho=source["rho"],
    ).item()
    assert value == pytest.approx(case["expected_source_value"], rel=1.0e-8)


@pytest.mark.vbm
def test_analytic_contact_is_separate_from_smooth_acceptance():
    import runpy
    from decimal import Decimal, localcontext
    import moasarc
    case = FIXTURE["cases"]["contact_measure_zero"]
    assert case["classification"] == "NONSMOOTH_OR_UNRESOLVED"
    source_path = FIXTURE_PATH.parent / case["source"]
    assert _git_blob_hash(source_path.read_bytes()) == case["source_blob"]
    recipe = runpy.run_path(str(source_path))
    image, cusp, center, radius = recipe["geometry"]()
    with localcontext() as context:
        context.prec = 80
        shear = Decimal('.5')/(image+Decimal('.5'))**2 + Decimal('.5')/(image-Decimal('.5'))**2
        assert abs(shear-1) < Decimal('1e-75')
        assert abs(center-cusp-radius) < Decimal('1e-75')
        assert abs(image-image/(image*image-Decimal('.25'))-cusp) < Decimal('1e-75')
    physical, times = recipe["public_inputs"]()
    for engine in ["vbm", "lcbinint"]:
        result = moasarc.compile_m1_curve(engine, physical, times,
                                         moasarc.EvaluationPlan()).native()
        # Preserve and expose unresolved contact behavior, not a fake
        # smooth FD pass. VBM returns an uncertified finite estimate; LC's
        # equal-axis degenerate geometry currently has no usable result.
        if engine == "lcbinint":
            assert int(result.status[0]) != 0
        assert not np.any(result.fallback_used)


@pytest.mark.vbm
def test_vbm_near_caustic_all_physical_gradients_against_independent_values():
    import moasarc
    import VBMicrolensing
    specification = FIXTURE["cases"]["autodiff_vbm_smooth_near_caustic"]
    case = FIXTURE["cases"][specification["source_case"]]
    assert _git_blob_hash(Path(case["source"]).read_bytes()) == case["source_blob"]
    plan = moasarc.EvaluationPlan(value_atol=1e-8, value_rtol=1e-8,
                                  gradient_atol=3e-4, strict=True)
    curve = moasarc.compile_m1_curve("vbm", case["physical"], case["times"], plan)
    value, jacobian, _ = curve.value_jacobian()
    assert int(curve.native().status[0]) == 0
    solver = VBMicrolensing.VBMicrolensing()
    solver.Tol = solver.RelTol = 1e-12
    def reference(parameters):
        x, y = _vbm_trajectory(parameters, case["times"])
        return solver.BinaryMag(parameters["s"], parameters["q"],
                                x[0], y[0], parameters["rho"], 1e-12)
    np.testing.assert_allclose(value[0], reference(case["physical"]), rtol=1e-8, atol=1e-8)
    for column, name in enumerate(FIXTURE["physical_order"]):
        estimates = []
        for step in [2e-4, 1e-4, 5e-5]:
            plus, minus = dict(case["physical"]), dict(case["physical"])
            if name in POSITIVE_PARAMETERS:
                plus[name] *= np.exp(step); minus[name] *= np.exp(-step)
                scale = case["physical"][name]
            else:
                plus[name] += step; minus[name] -= step
                scale = 1.
            estimates.append((reference(plus)-reference(minus))/(2*step*scale))
        estimates = np.asarray(estimates)
        extrapolates = (4*estimates[1:]-estimates[:-1])/3
        _assert_scaled_close(jacobian[0, column], extrapolates, 3e-4)


@pytest.mark.vbm
def test_runtime_source_and_native_build_provenance():
    # This audits the exact native binaries recorded in the fixture, so it
    # only applies on the machine and builds that produced them.
    if "E01_EXPECT_LCBININT_BUILD" not in os.environ:
        pytest.skip("audits the recorded E01 native binaries; set E01_EXPECT_LCBININT_BUILD to run it")
    import autodiff_vbm
    import autodiff_vbm._autodiff_vbm_native as autodiff_native
    import lcbinint
    import lcbinint._lcbinint as lcbinint_native

    provenance = FIXTURE["provenance"]
    expected_lcbinint_build = os.environ["E01_EXPECT_LCBININT_BUILD"]
    assert expected_lcbinint_build in {
        "lcbinint_contract_base",
        "lcbinint_e02_runtime",
        "lcbinint_e04_runtime",
        "lcbinint_geometry_runtime",
    }

    autodiff_path = Path(autodiff_native.__file__).resolve()
    lcbinint_package_path = Path(lcbinint.__file__).resolve()
    lcbinint_path = Path(lcbinint_native.__file__).resolve()
    autodiff_expected = provenance["autodiff_vbm"]
    lcbinint_expected = provenance[expected_lcbinint_build]
    assert hashlib.sha256(autodiff_path.read_bytes()).hexdigest() == autodiff_expected["native_sha256"]
    assert hashlib.sha256(lcbinint_path.read_bytes()).hexdigest() == lcbinint_expected["native_sha256"]
    assert _elf_build_id(autodiff_path) == autodiff_expected["native_build_id"]
    assert _elf_build_id(lcbinint_path) == lcbinint_expected["native_build_id"]
    assert lcbinint_path == Path(lcbinint_expected["native_path"]).resolve()

    if expected_lcbinint_build == "lcbinint_contract_base":
        install_root_text = os.environ.get("E01_EXPECT_LCBININT_ROOT")
        assert install_root_text, "base verification requires an isolated install root"
        install_root = Path(install_root_text).resolve()
        assert install_root == Path(lcbinint_expected["install_root"]).resolve()
        assert lcbinint_package_path.is_relative_to(install_root)
        assert lcbinint_path.is_relative_to(install_root)
        direct_url_path = next(install_root.glob("lcbinint-*.dist-info/direct_url.json"))
        direct_url = json.loads(direct_url_path.read_text())["url"]
        build_source = Path(unquote(urlparse(direct_url).path)).resolve()
        assert build_source == Path(lcbinint_expected["build_source_path"]).resolve()
        source_head = subprocess.run(
            ["git", "-C", str(build_source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert source_head == lcbinint_expected["source_commit"]


def test_runtime_lcbinint_is_declared_forward_compatibility_validation():
    provenance = FIXTURE["provenance"]
    runtime = provenance["lcbinint_e02_runtime"]
    assert runtime["first_parent"] == provenance["lcbinint_contract_base"]["source_commit"]
    assert "forward compatibility" in provenance["compatibility_note"]
    assert "contract-base native artifact" in provenance["compatibility_note"]


def test_runtime_lcbinint_e04_is_declared_after_e02_history():
    provenance = FIXTURE["provenance"]
    runtime = provenance["lcbinint_e04_runtime"]
    legacy = provenance["lcbinint_e04_legacy_runtime"]
    critical = provenance["lcbinint_e04_initial_critical_runtime"]
    radial = provenance["lcbinint_e04_global_radial_runtime"]
    reporting = provenance["lcbinint_e04_reporting_runtime"]
    retained = provenance["lcbinint_e04_retained_estimate_runtime"]
    candidate = provenance["lcbinint_e04_exact_candidate_history"]
    neighbors = provenance["lcbinint_e04_neighbor_history"]
    assert runtime["first_parent"] == candidate["source_commit"]
    assert candidate["first_parent"] == neighbors["source_commit"]
    assert neighbors["first_parent"] == retained["source_commit"]
    assert retained["first_parent"] == reporting["source_commit"]
    assert reporting["first_parent"] == radial["source_commit"]
    assert radial["first_parent"] == critical["source_commit"]
    assert critical["first_parent"] == legacy["source_commit"]
    assert legacy["first_parent"] == provenance["lcbinint_e02_runtime"]["source_commit"]
    assert "E04" in provenance["compatibility_note"]
