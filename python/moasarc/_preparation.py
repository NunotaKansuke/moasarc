"""Engine-specific preparation owned by a moasarc curve adapter.

Preparation is intentionally separate from the numerical target.  It records
which backend plan was calibrated and may provide a fixed grouped callable,
while the physical geometry and all of its derivatives continue to be
constructed by :mod:`moasarc._geometry`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PreparationReport:
    """Small, serialisable view of one preparation attempt."""

    engine: str
    policy: str
    status: str
    plan_id: str | None
    methods: tuple[str, ...] = ()
    resolutions: tuple[int, ...] = ()
    groups: int = 0
    elapsed_seconds: float = 0.0
    calls: int = 0
    reused: bool = False
    geometry_fingerprint: str | None = None
    reason: str | None = None
    support_count: int | None = None
    maximum_initial_error: float | None = None
    maximum_initial_gradient_error: float | None = None

    @property
    def prepared(self) -> bool:
        return self.status == "prepared"

    def as_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "policy": self.policy,
            "status": self.status,
            "plan_id": self.plan_id,
            "methods": list(self.methods),
            "resolutions": list(self.resolutions),
            "groups": self.groups,
            "elapsed_seconds": self.elapsed_seconds,
            "calls": self.calls,
            "reused": self.reused,
            "geometry_fingerprint": self.geometry_fingerprint,
            "reason": self.reason,
            "support_count": self.support_count,
            "maximum_initial_error": self.maximum_initial_error,
            "maximum_initial_gradient_error": self.maximum_initial_gradient_error,
        }


@dataclass(frozen=True)
class PreparedPlan:
    """Backend callable and immutable metadata retained by a curve."""

    function: Any
    methods: tuple[int, ...]
    resolutions: tuple[int, ...]
    geometry_fingerprint: str
    report: PreparationReport
    # A prepared route is allowed to have a fixed, finite-source fallback.
    # This is deliberately another planned callable, never the legacy
    # algebraic-critical-events path.  Keeping it on the immutable plan means
    # a support failure during a traced evaluation cannot trigger route
    # discovery (or an uncertified NaN-producing native call).
    fallback_function: Any = None
    fallback_methods: tuple[int, ...] = ()
    fallback_resolutions: tuple[int, ...] = ()


def _geometry_fingerprint(x, y, separation, mass_ratio, source_radius) -> str:
    digest = hashlib.sha256()
    for value in (x, y, separation, mass_ratio, source_radius):
        array = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _plan_id(engine, policy, methods, resolutions, configuration, geometry_fp):
    payload = {
        "engine": engine,
        "policy": policy,
        "methods": list(methods),
        "resolutions": list(resolutions),
        "configuration": configuration,
        "geometry": geometry_fp,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]


def _as_geometry_arrays(geometry):
    if len(geometry) != 5:
        raise ValueError("prepared geometry must contain x, y, rho, q, separation")
    x, y, rho, q, separation = (
        np.asarray(value, dtype=np.float64) for value in geometry
    )
    if x.ndim != 1 or x.size == 0 or y.shape != x.shape:
        raise ValueError("prepared source coordinates must be a non-empty 1-D batch")
    if separation.shape != x.shape:
        separation = np.broadcast_to(separation, x.shape)
    if rho.ndim != 0 or q.ndim != 0:
        raise ValueError("planned preparation currently requires scalar q and rho")
    arrays = (x, y, rho, q, separation)
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise ValueError("prepared geometry must be finite")
    return arrays


def _mask_for(plan, count):
    mask = plan.finite_mask
    if isinstance(mask, str):
        return np.full(count, mask == "all_true", dtype=bool)
    result = np.asarray(mask, dtype=bool)
    if result.shape != (count,):
        raise ValueError("evaluation-plan finite mask does not match preparation times")
    return result


def _candidate_resolution(options, plan):
    requested = getattr(options, "source_bins", None)
    maximum = getattr(options, "max_source_bins", None) or 128
    maximum = max(2, int(maximum))
    if isinstance(requested, str) and requested == "auto":
        requested = None
    value = 64 if requested is None else int(requested)
    return min(maximum, max(2, value))


# ``binary_magnification_native_pipeline_trajectory`` accepts only the
# calibrated resolution buckets.  Keep this small copy in the moasarc
# preparation boundary rather than making a private lcbinint implementation
# detail part of the public API.
_NATIVE_RESOLUTION_BUCKETS = (
    16, 24, 32, 40, 50, 64, 80, 100, 128, 160, 200, 256, 320, 400
)


def _native_reference_resolution(options, plan):
    requested = _candidate_resolution(options, plan)
    for resolution in _NATIVE_RESOLUTION_BUCKETS:
        if resolution >= requested:
            return resolution
    return _NATIVE_RESOLUTION_BUCKETS[-1]


def _native_route_reference(
    source_x,
    source_y,
    separation,
    mass_ratio,
    source_radius,
    limb_c,
    limb_d,
    *,
    options,
    plan,
):
    """Evaluate lcbinint's ordinary finite-source dispatcher once at prepare.

    The returned route/magnification is a preparation-time oracle.  The
    steady-state moasarc callable is still built from ``planned`` fixed-route
    functions below, so no route discovery is performed inside an HMC trace.
    """

    from lcbinint_jax.trajectory import binary_magnification_native_pipeline_trajectory

    moment_mode = (
        "uniform" if limb_c == 0.0 and limb_d == 0.0
        else "linear" if limb_d == 0.0
        else "two_coefficient"
    )
    return binary_magnification_native_pipeline_trajectory(
        source_x,
        source_y,
        separation,
        mass_ratio,
        source_radius,
        limb_c,
        limb_d,
        absolute_tolerance=plan.value_atol,
        relative_tolerance=plan.value_rtol,
        maximum_source_bins=_native_reference_resolution(options, plan),
        moment_mode=moment_mode,
    )


def _native_method_plan(result, *, finite_mask, planned):
    """Translate the ordinary lcbinint dispatcher into planned route codes.

    ``trajectory`` reports the native route actually used at each epoch:
    4=point, 0=hexadecapole, 1=Cartesian inverse-ray, 2=polar inverse-ray,
    and 3=source-plane quadrature.  The planned ABI has the same finite
    source choices except that source-plane is represented by Cartesian.  A
    row without a finite native certificate is armed on Cartesian so it can
    still be evaluated by a finite-source route at the compile boundary.
    """

    native_method = np.asarray(result.method, dtype=np.int32)
    native_support = np.asarray(result.support_valid, dtype=bool)
    native_value = np.asarray(result.magnification, dtype=float)
    usable = (
        native_support
        & np.isfinite(native_value)
        & np.asarray(finite_mask, dtype=bool)
    )
    methods = np.full(native_method.shape, planned.CARTESIAN, dtype=int)
    methods[native_method == 4] = planned.POINT_SOURCE
    methods[native_method == 0] = planned.HEXADECAPOLE
    methods[native_method == 1] = planned.CARTESIAN
    methods[native_method == 2] = planned.POLAR
    # Source-plane is a finite-source route, but the planned ABI has no
    # separate source-plane code.  Cartesian inverse-ray is the conservative
    # reusable equivalent for the fixed plan.
    methods[native_method == 3] = planned.CARTESIAN
    methods = np.where(usable, methods, planned.CARTESIAN)
    methods = np.where(np.asarray(finite_mask, dtype=bool), methods, planned.POINT_SOURCE)
    return methods, native_support, native_value


def _fixed_fallback_methods(methods, resolutions, *, planned, maximum):
    """Build a finite-source-only fallback plan from a primary route plan."""

    methods = np.asarray(methods, dtype=int)
    resolutions = np.asarray(resolutions, dtype=int)
    fallback_methods = np.full(methods.shape, planned.CARTESIAN, dtype=int)
    fallback_methods[methods == planned.POINT_SOURCE] = planned.HEXADECAPOLE
    fallback_methods[methods == planned.HEXADECAPOLE] = planned.CARTESIAN
    fallback_methods[methods == planned.POLAR] = planned.CARTESIAN
    fallback_methods[methods == planned.CARTESIAN] = planned.CARTESIAN
    trajectory_code = getattr(planned, "TRAJECTORY", None)
    if trajectory_code is not None:
        fallback_methods[methods == trajectory_code] = trajectory_code
    fallback_resolution = max(
        2,
        int(maximum),
        int(np.max(resolutions)) if resolutions.size else 2,
    )
    fallback_resolutions = np.where(
        np.isin(fallback_methods, (planned.CARTESIAN, planned.POLAR)),
        fallback_resolution,
        0,
    )
    return fallback_methods, fallback_resolutions


def _make_planned_function(planned, methods, resolutions, moment_mode, plan):
    """Call both supported lcbinint planned-ABI generations.

    The repository's current branch accepts explicit tolerance controls, while
    the installed stable lcbinint wheel keeps those controls in its route
    defaults.  moasarc can use either without changing the public engine API.
    """

    kwargs = {"moment_mode": moment_mode}
    parameters = inspect.signature(planned.make_result_function).parameters
    if "absolute_tolerance" in parameters:
        kwargs.update(
            absolute_tolerance=plan.value_atol,
            relative_tolerance=plan.value_rtol,
        )
    return planned.make_result_function(methods, resolutions, **kwargs)


def prepare_lcbinint_geometry(
    *,
    geometry,
    plan,
    options,
    baseline,
    engine="lcbinint",
    policy="prepared",
):
    """Calibrate a lcbinint route for a geometry batch.

    Static binaries use grouped fixed-route kernels.  For an orbiting binary
    finite-source rows use the native trajectory dispatcher when that ABI is
    available (otherwise a fixed Cartesian plan), retaining one compiled call.
    For a static limb-darkened curve, the ordinary lcbinint finite-source dispatcher
    is the preparation reference; the algebraic critical-event result is not
    used because it is undefined away from a caustic.  Uniform-source plans
    retain their established algebraic reference.
    """

    started = time.perf_counter()
    try:
        x, y, rho, q, separation = _as_geometry_arrays(geometry)
    except Exception as error:
        return None, PreparationReport(
            engine, policy, "rejected", None, elapsed_seconds=time.perf_counter() - started,
            reason=str(error),
        )

    try:
        import jax
        import jax.numpy as jnp
        from lcbinint_jax import planned
        from lcbinint_jax.multipole import binary_point_source_magnification
        from lcbinint_jax.cpp_backend import binary_routing_diagnostics_batch_ffi
        method_names = getattr(
            planned,
            "METHOD_NAMES",
            ("point_source", "hexadecapole", "inverse_ray_cartesian", "inverse_ray_polar"),
        )

        finite_mask = _mask_for(plan, x.size)
        constant_separation = bool(
            np.allclose(separation, separation[0], rtol=0.0, atol=2.0e-13)
        )
        separation_scalar = jnp.asarray(separation[0], dtype=jnp.float64)
        separation_argument = (
            separation_scalar
            if constant_separation
            else jnp.asarray(separation, dtype=jnp.float64)
        )
        q_scalar = jnp.asarray(q, dtype=jnp.float64)
        rho_scalar = jnp.asarray(rho, dtype=jnp.float64)
        jx, jy = jnp.asarray(x), jnp.asarray(y)
        c, d = plan.fixed_limb_darkening
        native_reference = None
        native_support = None
        native_reference_value = None
        # For a limb-darkened static binary, the ordinary lcbinint dispatcher
        # is the route oracle.  The result is consumed only at preparation;
        # the installed callable below is still a fixed grouped plan.
        if constant_separation and (c != 0.0 or d != 0.0):
            native_reference = _native_route_reference(
                jx,
                jy,
                separation_scalar,
                q_scalar,
                rho_scalar,
                c,
                d,
                options=options,
                plan=plan,
            )
            methods, native_support, native_reference_value = _native_method_plan(
                native_reference,
                finite_mask=finite_mask,
                planned=planned,
            )
        elif not constant_separation:
            # Route safety may change with s(t).  The trajectory FFI performs
            # the per-epoch finite-source dispatch in one native call while
            # retaining one compiled call.
            trajectory_code = getattr(planned, "TRAJECTORY", planned.CARTESIAN)
            methods = np.where(
                finite_mask, trajectory_code, planned.POINT_SOURCE
            )
            resolutions = np.where(
                methods == trajectory_code,
                _candidate_resolution(options, plan),
                0,
            )
        else:
            point = jax.vmap(
                lambda sx, sy: binary_point_source_magnification(
                    sx, sy, separation_scalar, q_scalar
                )
            )(jx, jy)
            diagnostics = binary_routing_diagnostics_batch_ffi(
                jx,
                jy,
                point.magnification,
                separation_scalar,
                q_scalar,
                rho_scalar,
                absolute_tolerance=plan.value_atol,
                relative_tolerance=plan.value_rtol,
            )
            point_safe = np.asarray(diagnostics.point_safe, dtype=bool)
            if not np.any(finite_mask):
                methods = np.full(x.shape, planned.POINT_SOURCE, dtype=int)
            else:
                # Uniform-source preparation retains the established
                # diagnostics route.  Limb-darkened rows take the native
                # route plan above because algebraic critical-event output is
                # not a valid baseline away from a caustic.
                methods = np.where(point_safe, planned.HEXADECAPOLE, planned.CARTESIAN)
                requested_grid = getattr(options, "inverse_ray_grid", None)
                if requested_grid == "polar":
                    methods = np.where(
                        point_safe, planned.HEXADECAPOLE, planned.POLAR
                    )
                elif requested_grid == "cartesian":
                    methods = np.where(
                        point_safe, planned.HEXADECAPOLE, planned.CARTESIAN
                    )
                methods = np.where(
                    finite_mask, methods, planned.POINT_SOURCE
                )
        resolution = _candidate_resolution(options, plan)
        if constant_separation:
            resolutions = np.where(
                np.isin(methods, (planned.CARTESIAN, planned.POLAR)),
                resolution,
                0,
            )

        finite_mask_jnp = jnp.asarray(finite_mask, dtype=jnp.bool_)
        if native_reference is not None:
            # The algebraic critical-event result is intentionally not used as
            # a value or gradient reference for limb darkening.  It can be NaN
            # for a perfectly valid far-from-caustic epoch.
            point_reference = np.asarray(
                jax.vmap(
                    lambda sx, sy: binary_point_source_magnification(
                        sx, sy, separation_scalar, q_scalar
                    )
                )(jx, jy).magnification,
                dtype=float,
            )
            reference_value = np.where(
                finite_mask,
                np.asarray(native_reference_value, dtype=float),
                point_reference,
            )
        else:
            reference_value = np.asarray(
                baseline(jx, jy, rho_scalar, q_scalar, separation_argument), dtype=float
            )
        budget = np.maximum(
            plan.value_atol,
            plan.value_rtol * np.maximum(np.abs(reference_value), 1.0),
        )

        if native_reference is not None:
            def reference_value_fn(xx, yy, rr, qq, ss):
                native_value = _native_route_reference(
                    xx,
                    yy,
                    ss,
                    qq,
                    rr,
                    c,
                    d,
                    options=options,
                    plan=plan,
                ).magnification
                point_value = jax.vmap(
                    lambda sx, sy: binary_point_source_magnification(
                        sx, sy, ss, qq
                    )
                )(xx, yy).magnification
                return jnp.where(finite_mask_jnp, native_value, point_value)
        else:
            def reference_value_fn(xx, yy, rr, qq, ss):
                return baseline(
                    xx, yy, rr, qq, jnp.broadcast_to(ss, xx.shape)
                )

        # Each geometry row is independent.  JVPs with one row-wise tangent
        # therefore recover the local derivative columns without materialising
        # the O(N^2) jacfwd arrays used by the old preparation path.
        def local_jacobian(value_fn):
            args = (jx, jy, rho_scalar, q_scalar, separation_argument)
            tangents = (
                (jnp.ones_like(jx), jnp.zeros_like(jy), jnp.zeros_like(rho_scalar),
                 jnp.zeros_like(q_scalar), jnp.zeros_like(separation_argument)),
                (jnp.zeros_like(jx), jnp.ones_like(jy), jnp.zeros_like(rho_scalar),
                 jnp.zeros_like(q_scalar), jnp.zeros_like(separation_argument)),
                (jnp.zeros_like(jx), jnp.zeros_like(jy), jnp.ones_like(rho_scalar),
                 jnp.zeros_like(q_scalar), jnp.zeros_like(separation_argument)),
                (jnp.zeros_like(jx), jnp.zeros_like(jy), jnp.zeros_like(rho_scalar),
                 jnp.ones_like(q_scalar), jnp.zeros_like(separation_argument)),
                (jnp.zeros_like(jx), jnp.zeros_like(jy), jnp.zeros_like(rho_scalar),
                 jnp.zeros_like(q_scalar), jnp.ones_like(separation_argument)),
            )
            return np.stack(
                [np.asarray(jax.jvp(value_fn, args, tangent)[1]) for tangent in tangents],
                axis=1,
            )

        try:
            reference_local = local_jacobian(reference_value_fn)
            reference_finite = np.isfinite(reference_value) & np.all(
                np.isfinite(reference_local), axis=1
            )
        except Exception:
            reference_local = None
            reference_finite = np.isfinite(reference_value)

        # A small bounded refinement is preparation work, not a production
        # fallback.  Rows that do not certify are switched from hexadecapole
        # to Cartesian first, then Cartesian bins are doubled up to the
        # caller's cap.  The installed plan remains fixed afterwards.
        maximum = max(2, int(getattr(options, "max_source_bins", None) or 128))
        result = None
        maximum_gradient_error = None
        gradient_passed = np.zeros(x.shape, dtype=bool)
        for _ in range(4):
            methods_tuple = tuple(int(value) for value in methods)
            resolutions_tuple = tuple(int(value) for value in resolutions)
            function = _make_planned_function(
                planned,
                methods_tuple,
                resolutions_tuple,
                moment_mode=(
                    "uniform" if c == 0.0 and d == 0.0
                    else "linear" if d == 0.0
                    else "two_coefficient"
                ),
                plan=plan,
            )
            result = function(
                jx,
                jy,
                separation_argument,
                q_scalar,
                rho_scalar,
                jnp.asarray(c, dtype=jnp.float64),
                jnp.asarray(d, dtype=jnp.float64),
            )
            if hasattr(result.magnification, "block_until_ready"):
                result.magnification.block_until_ready()
            values = np.asarray(result.magnification, dtype=float)
            support = np.asarray(result.support_valid, dtype=bool)
            passed = support & np.isfinite(values) & reference_finite
            passed &= np.abs(values - reference_value) <= budget
            # Value agreement alone is insufficient for a differentiable
            # target.  Compare the five local geometry columns at the
            # calibration point before installing a planned callable.
            try:
                def planned_value_fn(xx, yy, rr, qq, ss):
                    return function(
                        xx,
                        yy,
                        ss,
                        qq,
                        rr,
                        jnp.asarray(c, dtype=jnp.float64),
                        jnp.asarray(d, dtype=jnp.float64),
                    ).magnification

                planned_local = local_jacobian(planned_value_fn)
                if reference_local is None:
                    raise RuntimeError("reference geometry JVP is not finite")
                gradient_difference = np.abs(planned_local - reference_local)
                maximum_gradient_error = float(np.nanmax(gradient_difference))
                gradient_budget = np.maximum(
                    plan.gradient_atol,
                    plan.value_rtol * np.maximum(np.abs(reference_local), 1.0),
                )
                gradient_passed = np.all(
                    np.isfinite(planned_local)
                    & np.isfinite(reference_local)
                    & (gradient_difference <= gradient_budget),
                    axis=1,
                )
                passed &= gradient_passed
            except Exception:
                maximum_gradient_error = float("inf")
                gradient_passed[:] = False
                passed[:] = False
            if np.all(passed):
                break
            changed = False
            hex_fail = (methods == planned.HEXADECAPOLE) & ~passed
            if np.any(hex_fail):
                methods[hex_fail] = planned.CARTESIAN
                resolutions[hex_fail] = resolution
                changed = True
            cart_fail = (methods == planned.CARTESIAN) & ~passed
            if np.any(cart_fail):
                next_resolution = min(maximum, max(resolution + 1, 2 * resolution))
                if next_resolution != resolution:
                    resolution = next_resolution
                    resolutions[cart_fail] = resolution
                    changed = True
            if not changed:
                break

        if result is None:
            raise RuntimeError("planned execution produced no result")
        values = np.asarray(result.magnification, dtype=float)
        support = np.asarray(result.support_valid, dtype=bool)
        passed = support & np.isfinite(values) & reference_finite
        passed &= np.abs(values - reference_value) <= budget
        passed &= gradient_passed
        if not np.all(passed):
            failed = np.flatnonzero(~passed)
            return None, PreparationReport(
                engine,
                policy,
                "rejected",
                None,
                methods=tuple(method_names[int(value)] for value in methods),
                resolutions=tuple(int(value) for value in resolutions),
                groups=len(set(zip(methods.tolist(), resolutions.tolist()))),
                elapsed_seconds=time.perf_counter() - started,
                reason=f"candidate did not match finite-source reference at rows {failed[:8].tolist()}",
                support_count=int(np.count_nonzero(support)),
                maximum_initial_error=float(
                    np.nanmax(np.abs(values - reference_value))
                ),
                maximum_initial_gradient_error=maximum_gradient_error,
            )

        geometry_fp = _geometry_fingerprint(x, y, separation, q, rho)
        configuration = {
            "value_atol": plan.value_atol,
            "value_rtol": plan.value_rtol,
            "limb_darkening": [c, d],
            "finite_mask": finite_mask.tolist(),
        }
        plan_id = _plan_id(
            engine,
            policy,
            methods.tolist(),
            resolutions.tolist(),
            configuration,
            geometry_fp,
        )
        report = PreparationReport(
            engine,
            policy,
            "prepared",
            plan_id,
            methods=tuple(method_names[int(value)] for value in methods),
            resolutions=tuple(int(value) for value in resolutions),
            groups=len(set(zip(methods.tolist(), resolutions.tolist()))),
            elapsed_seconds=time.perf_counter() - started,
            geometry_fingerprint=geometry_fp,
            support_count=int(np.count_nonzero(support)),
            maximum_initial_error=float(np.nanmax(np.abs(values - reference_value))),
            maximum_initial_gradient_error=maximum_gradient_error,
        )
        fallback_function = None
        fallback_methods_tuple = ()
        fallback_resolutions_tuple = ()
        # The fallback is compiled once beside the primary plan.  It is not a
        # discovery path: if a later parameter point invalidates the primary
        # support certificate, the evaluator selects this already-fixed
        # finite-source route.  This is what prevents the old algebraic
        # critical-event ABI from reappearing as an accidental NaN fallback.
        fallback_methods, fallback_resolutions = _fixed_fallback_methods(
            methods,
            resolutions,
            planned=planned,
            maximum=maximum,
        )
        fallback_methods[~finite_mask] = planned.POINT_SOURCE
        fallback_resolutions[~finite_mask] = 0
        if not np.array_equal(fallback_methods, methods) or native_reference is not None:
            fallback_methods_tuple = tuple(int(value) for value in fallback_methods)
            fallback_resolutions_tuple = tuple(int(value) for value in fallback_resolutions)
            fallback_function = _make_planned_function(
                planned,
                fallback_methods_tuple,
                fallback_resolutions_tuple,
                moment_mode=(
                    "uniform" if c == 0.0 and d == 0.0
                    else "linear" if d == 0.0
                    else "two_coefficient"
                ),
                plan=plan,
            )
        return (
            PreparedPlan(
                function=function,
                methods=tuple(int(value) for value in methods),
                resolutions=tuple(int(value) for value in resolutions),
                geometry_fingerprint=geometry_fp,
                report=report,
                fallback_function=fallback_function,
                fallback_methods=fallback_methods_tuple,
                fallback_resolutions=fallback_resolutions_tuple,
            ),
            report,
        )
    except Exception as error:
        return None, PreparationReport(
            engine,
            policy,
            "rejected",
            None,
            elapsed_seconds=time.perf_counter() - started,
            reason=f"{type(error).__name__}: {error}",
        )


def no_op_report(engine, policy, *, status="not_applicable", reason=None):
    return PreparationReport(engine, policy, status, None, reason=reason)


__all__ = ["PreparationReport", "PreparedPlan", "prepare_lcbinint_geometry", "no_op_report"]
