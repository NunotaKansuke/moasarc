"""Engine-specific preparation owned by a MOASARC curve adapter.

Preparation is intentionally separate from the numerical target.  It records
which backend plan was calibrated and may provide a fixed grouped callable,
while the physical geometry and all of its derivatives continue to be
constructed by :mod:`moasarc._geometry`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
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


def prepare_lcbinint_geometry(
    *,
    geometry,
    plan,
    options,
    baseline,
    engine="lcbinint",
    policy="prepared",
):
    """Calibrate a LCBININT route for a geometry batch.

    Static binaries use grouped fixed-route kernels.  For an orbiting binary
    finite-source rows use the native trajectory dispatcher, which accepts
    one separation value per epoch while retaining one compiled call.  In
    both cases the candidate is compared with the existing algebraic
    boundary result before it is installed.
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
        if not constant_separation:
            # Route safety may change with s(t).  The trajectory FFI performs
            # the per-epoch finite-source dispatch in one native call.
            methods = np.where(
                finite_mask, planned.TRAJECTORY, planned.POINT_SOURCE
            )
            resolutions = np.where(
                methods == planned.TRAJECTORY,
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
                # Finite-source rows use hexadecapole when the native
                # preflight says it is safe and Cartesian otherwise.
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
            resolutions = np.where(methods == planned.CARTESIAN, resolution, 0)

        c, d = plan.fixed_limb_darkening
        baseline_value = np.asarray(
            baseline(jx, jy, rho_scalar, q_scalar, separation_argument), dtype=float
        )
        budget = np.maximum(
            plan.value_atol,
            plan.value_rtol * np.maximum(np.abs(baseline_value), 1.0),
        )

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
            function = planned.make_result_function(
                methods_tuple,
                resolutions_tuple,
                moment_mode=("two_coefficient" if c or d else "uniform"),
                absolute_tolerance=plan.value_atol,
                relative_tolerance=plan.value_rtol,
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
            passed = support & np.isfinite(values) & np.isfinite(baseline_value)
            passed &= np.abs(values - baseline_value) <= budget
            # Value agreement alone is insufficient for a differentiable
            # target.  Compare the five local geometry columns at the
            # calibration point before installing a planned callable.
            try:
                def baseline_value_fn(xx, yy, rr, qq, ss):
                    return baseline(
                        xx, yy, rr, qq, jnp.broadcast_to(ss, xx.shape)
                    )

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

                baseline_jacobian = jax.jacfwd(
                    baseline_value_fn, argnums=(0, 1, 2, 3, 4)
                )(jx, jy, rho_scalar, q_scalar, separation_argument)
                planned_jacobian = jax.jacfwd(
                    planned_value_fn, argnums=(0, 1, 2, 3, 4)
                )(jx, jy, rho_scalar, q_scalar, separation_argument)
                def local_column(value):
                    array = np.asarray(value)
                    if array.ndim == 2 and array.shape == (x.size, x.size):
                        return np.diag(array)
                    return array

                baseline_local = np.stack(
                    (
                        np.diag(np.asarray(baseline_jacobian[0])),
                        np.diag(np.asarray(baseline_jacobian[1])),
                        local_column(baseline_jacobian[2]),
                        local_column(baseline_jacobian[3]),
                        local_column(baseline_jacobian[4]),
                    ),
                    axis=1,
                )
                planned_local = np.stack(
                    (
                        np.diag(np.asarray(planned_jacobian[0])),
                        np.diag(np.asarray(planned_jacobian[1])),
                        local_column(planned_jacobian[2]),
                        local_column(planned_jacobian[3]),
                        local_column(planned_jacobian[4]),
                    ),
                    axis=1,
                )
                gradient_difference = np.abs(planned_local - baseline_local)
                maximum_gradient_error = float(np.nanmax(gradient_difference))
                gradient_budget = np.maximum(
                    plan.gradient_atol,
                    plan.value_rtol * np.maximum(np.abs(baseline_local), 1.0),
                )
                gradient_passed = np.all(
                    np.isfinite(planned_local)
                    & np.isfinite(baseline_local)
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
        passed = support & np.isfinite(values) & np.isfinite(baseline_value)
        passed &= np.abs(values - baseline_value) <= budget
        passed &= gradient_passed
        if not np.all(passed):
            failed = np.flatnonzero(~passed)
            return None, PreparationReport(
                engine,
                policy,
                "rejected",
                None,
                methods=tuple(planned.METHOD_NAMES[int(value)] for value in methods),
                resolutions=tuple(int(value) for value in resolutions),
                groups=len(set(zip(methods.tolist(), resolutions.tolist()))),
                elapsed_seconds=time.perf_counter() - started,
                reason=f"candidate did not match algebraic baseline at rows {failed[:8].tolist()}",
                support_count=int(np.count_nonzero(support)),
                maximum_initial_error=float(
                    np.nanmax(np.abs(values - baseline_value))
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
            methods=tuple(planned.METHOD_NAMES[int(value)] for value in methods),
            resolutions=tuple(int(value) for value in resolutions),
            groups=len(set(zip(methods.tolist(), resolutions.tolist()))),
            elapsed_seconds=time.perf_counter() - started,
            geometry_fingerprint=geometry_fp,
            support_count=int(np.count_nonzero(support)),
            maximum_initial_error=float(np.nanmax(np.abs(values - baseline_value))),
            maximum_initial_gradient_error=maximum_gradient_error,
        )
        return (
            PreparedPlan(
                function=function,
                methods=tuple(int(value) for value in methods),
                resolutions=tuple(int(value) for value in resolutions),
                geometry_fingerprint=geometry_fp,
                report=report,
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
