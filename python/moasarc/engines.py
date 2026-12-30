"""Backend-neutral differentiable magnification engines."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings
from typing import Mapping

import numpy as np

from .physics import LimbDarkening, MicrolensModel, Numerics


_ENGINE_NAMES = {"auto", "vbm", "lcbinint"}
_PHYSICAL_ORDER = ("t0", "tE", "u0", "alpha", "s", "q", "rho")
_GEOMETRY_ORDER = ("source_x", "source_y", "rho", "q_native", "separation")
_STATUS_CODES = {"OK": 0, "INVALID_INPUT": 1, "VALUE_UNCERTIFIED": 2,
                 "GRAD_UNCERTIFIED": 3, "ROOT_FAILURE": 4,
                 "CAPACITY_EXCEEDED": 5, "FALLBACK_EXHAUSTED": 6,
                 "VALUE_ERROR_UNAVAILABLE": 7}
_UNAVAILABLE = -1


@dataclass(frozen=True)
class _ValidatedM1Inputs:
    times: np.ndarray
    finite_mask: object
    parameter_order: tuple = _PHYSICAL_ORDER
    geometry_order: tuple = _GEOMETRY_ORDER


@dataclass(frozen=True)
class EvaluationPlan:
    """Immutable numerical target for one static-binary M1 curve.

    This is deliberately separate from :class:`Numerics`: a plan freezes every
    tolerance/policy that may affect a native result.  ``finite_mask`` may be
    the explicit ``adaptive`` sentinel; in that mode VBM reselects its route
    at each primal state and keeps the selected branch local to its JVP.
    """
    value_atol: float = 1.0e-4
    value_rtol: float = 1.0e-4
    gradient_atol: float = 3.0e-4
    refinement_policy_id: str = "engine-m1-explicit"
    fallback_policy_id: str = "none"
    strict: bool = False
    warn_on_uncertified: bool = False
    finite_mask: object = "all_true"
    fixed_limb_darkening: object = field(default_factory=lambda: (0.0, 0.0))
    engine_id: str = ""
    integrator_id: str = ""
    engine_commit: str = ""
    native_build_id: str = ""
    native_sha256: str = ""
    native_refinement_policy_id: str = ""
    coordinate_contract: str = "moasarc-vbm-com-v1"
    dtype: str = "float64"

    def __post_init__(self):
        if isinstance(self.finite_mask, str) and self.finite_mask not in {
            "all_true", "all_false", "adaptive"
        }:
            raise ValueError(
                "finite_mask must be 'all_true', 'all_false', 'adaptive', "
                "or a bool array"
            )
        for name in ("value_atol", "value_rtol", "gradient_atol"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.fallback_policy_id != "none":
            raise ValueError("only fallback_policy_id='none' is supported by M1 adapters")
        ld = self.fixed_limb_darkening
        if isinstance(ld, Mapping):
            ld = (ld.get("c", 0.0), ld.get("d", 0.0))
        if len(ld) != 2 or not all(np.isfinite(float(v)) for v in ld):
            raise ValueError("fixed_limb_darkening must be finite (c, d)")
        object.__setattr__(self, "fixed_limb_darkening", (float(ld[0]), float(ld[1])))
        if not isinstance(self.finite_mask, str):
            mask = np.asarray(self.finite_mask)
            if mask.ndim != 1 or mask.dtype != np.bool_:
                raise TypeError("finite_mask must be a rank-1 bool array")
            # Snapshot rather than retaining a caller-owned ndarray.
            object.__setattr__(self, "finite_mask", tuple(bool(x) for x in mask))

    @classmethod
    def coerce(cls, plan):
        return plan if isinstance(plan, cls) else cls(**dict(plan))

    def validate_inputs(self, times, finite_mask=None):
        array = np.asarray(times)
        if np.iscomplexobj(array):
            raise TypeError("times must be real")
        if array.ndim != 1 or array.size == 0:
            raise ValueError("times must have a nonempty rank-1 shape")
        mask_value = self.finite_mask if finite_mask is None else finite_mask
        if isinstance(mask_value, str) and mask_value == "adaptive":
            mask = None
        elif isinstance(mask_value, str):
            mask = np.full(array.shape, mask_value == "all_true", dtype=bool)
        else:
            mask = np.asarray(mask_value)
            if mask.dtype != np.bool_:
                raise TypeError("finite_mask must have bool dtype")
            if mask.shape != array.shape:
                raise ValueError("finite_mask must have the same shape as times")
        return _ValidatedM1Inputs(np.asarray(array, dtype=np.float64), mask)

    def identity(self):
        mask = self.finite_mask
        if not isinstance(mask, str): mask = list(mask)
        return {"engine_id": self.engine_id, "integrator_id": self.integrator_id,
                "engine_commit": self.engine_commit, "native_build_id": self.native_build_id,
                "native_sha256": self.native_sha256,
                "native_refinement_policy_id": self.native_refinement_policy_id,
                "coordinate_contract": self.coordinate_contract, "value_atol": self.value_atol,
                "value_rtol": self.value_rtol, "gradient_atol": self.gradient_atol,
                "finite_mask": mask, "refinement_policy_id": self.refinement_policy_id,
                "fallback_policy_id": self.fallback_policy_id, "strict": self.strict,
                "fixed_limb_darkening": list(self.fixed_limb_darkening), "dtype": self.dtype}

    def plan_hash(self):
        return hashlib.sha256(json.dumps(self.identity(), sort_keys=True).encode()).hexdigest()


@dataclass
class NativeM1Result:
    A: object
    J_geom: object
    value_error: object
    gradient_error: object
    status: object
    method: object
    diagnostics: dict
    fallback_used: object
    refinement_level: object
    metadata: dict

    @property
    def aggregates(self):
        status = np.asarray(self.status)
        ve, ge = np.asarray(self.value_error), np.asarray(self.gradient_error)
        result = {"point_count": int(np.count_nonzero(np.asarray(self.method) == self.metadata["point_method_code"])),
                "finite_count": int(np.count_nonzero(np.asarray(self.method) == self.metadata["finite_method_code"])),
                "fallback_count": int(np.count_nonzero(np.asarray(self.fallback_used))),
                "value_failed_count": int(np.count_nonzero(status == _STATUS_CODES["VALUE_UNCERTIFIED"])),
                "value_uncertified_count": int(np.count_nonzero(status == _STATUS_CODES["VALUE_UNCERTIFIED"])),
                "structural_failure_count": int(np.count_nonzero(np.isin(status, [1,4,5,6]))),
                "gradient_uncertified_count": int(np.count_nonzero(status == _STATUS_CODES["GRAD_UNCERTIFIED"])),
                "invalid_count": int(np.count_nonzero(status == _STATUS_CODES["INVALID_INPUT"])),
                "worst_value_error": float(np.max(ve[np.isfinite(ve)])) if np.any(np.isfinite(ve)) else np.nan,
                "worst_gradient_error": float(np.max(ge[np.isfinite(ge)])) if np.any(np.isfinite(ge)) else np.nan}
        if "hexadecapole_method_code" in self.metadata:
            result["hexadecapole_count"] = int(
                np.count_nonzero(
                    np.asarray(self.method)
                    == self.metadata["hexadecapole_method_code"]
                )
            )
        return result


def _warn_numerical_status(engine, status):
    """Host-side opt-in reporting; diagnostics never change numerical results."""
    codes, counts = np.unique(np.asarray(status), return_counts=True)
    names = {value: key for key, value in _STATUS_CODES.items()}
    problems = [f"{names.get(int(code), str(int(code)))}={count}"
                for code, count in zip(codes, counts) if code != 0]
    if problems:
        warnings.warn(f"{engine} numerical diagnostics: " + ", ".join(problems)
                      + "; inspect status and error estimates; approximate results are not certificates",
                      RuntimeWarning, stacklevel=2)


def _physical_array(values):
    import jax
    import jax.numpy as jnp
    try:
        return tuple(jnp.asarray(values[name], dtype=jnp.float64) for name in _PHYSICAL_ORDER)
    except KeyError as error:
        raise ValueError(f"missing physical M1 parameter {error.args[0]}") from error


def _eager_validate_physical(values):
    # Do not turn traced invalid values into a different model; native ABI
    # closes them with INVALID_INPUT/NaNs.
    for name in _PHYSICAL_ORDER:
        value = values[name]
        if _is_tracer(value):
            continue
        scalar = np.asarray(value)
        if scalar.ndim != 0 or not np.isfinite(scalar):
            raise ValueError(f"{name} must be a finite scalar")
        if name in {"tE", "s", "q", "rho"} and float(scalar) <= 0:
            raise ValueError(f"{name} must be strictly positive")


def _is_tracer(value):
    try:
        import jax
        return isinstance(value, jax.core.Tracer)
    except ImportError:
        return False


def _require_cpu_x64():
    import jax
    if not jax.config.jax_enable_x64:
        raise RuntimeError("M1 native adapters require JAX x64; enable jax_enable_x64 before import")
    if jax.default_backend() != "cpu":
        raise RuntimeError("M1 native adapters are CPU-only")


def _runtime_provenance(module, *, source_module=None):
    """Read source commit and native ELF identity from the imported runtime."""
    module_path = Path(module.__file__).resolve()
    commit = "unavailable"
    source_path = Path((source_module or module).__file__).resolve()
    # A CMake build may live in the caller's repository. Resolve the
    # dependency source before looking up a Git commit in that case.
    for parent in source_path.parents:
        cache = parent / "CMakeCache.txt"
        if cache.is_file():
            for line in cache.read_text(errors="replace").splitlines():
                if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="):
                    source_path = Path(line.partition("=")[2]) / "CMakeLists.txt"
                    break
            break
        if (parent / ".git").exists():
            break
    for parent in source_path.parents:
        upstream = parent / "UPSTREAM_COMMIT"
        if upstream.is_file():
            revision = upstream.read_text().strip()
            if len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
                commit = revision
                break
        if (parent / ".git").exists():
            try:
                completed = subprocess.run(["git", "-C", str(parent), "rev-parse", "HEAD"], capture_output=True, text=True)
            except FileNotFoundError:
                break
            if completed.returncode == 0: commit = completed.stdout.strip(); break
    native = module_path if module_path.suffix == ".so" else next(
        (candidate for candidate in module_path.parent.glob("*.so") if candidate.is_file()), None)
    if native is None:
        native = module_path
    digest = hashlib.sha256(native.read_bytes()).hexdigest()
    build = "unavailable"
    try:
        completed = subprocess.run(["readelf", "-n", str(native)], capture_output=True, text=True)
        for line in completed.stdout.splitlines():
            if "Build ID:" in line: build = line.split("Build ID:", 1)[1].strip(); break
    except FileNotFoundError:
        pass
    # Installed wheels need neither a git checkout nor readelf. Preserve the
    # missing fields honestly; the actual binary SHA remains available.
    return commit, digest, build


def _resolve_plan(engine, prototype):
    """Materialize a prototype into the immutable, runnable native target."""
    prototype = EvaluationPlan.coerce(prototype)
    if engine == "vbm":
        backend = _import_backend("autodiff_vbm")
        from autodiff_vbm import _autodiff_vbm_native
        commit, digest, build = _runtime_provenance(
            _autodiff_vbm_native, source_module=backend
        )
        c, d = prototype.fixed_limb_darkening
        if d != 0.0:
            raise ValueError(
                "autodiff-vbm currently supports only linear limb darkening "
                "with fixed_limb_darkening=(c, 0)"
            )
        if c != 0.0:
            _vbm_limb_darkening_api()
                # The VBM LD ABI owns the complete point/hexadecapole/finite
                # route.  moasarc passes geometry and tolerances only.
            integrator = "autodiff-vbm-linear-limb-darkening-v3"
            native_policy = "vbm-linear-limb-darkening-v3"
        else:
            if _vbm_native_contract_available():
                integrator = "autodiff-vbm-contract-v1"
            else:
                integrator = "autodiff-vbm-public-trajectory-v1"
                native_policy = "vbm-public-trajectory-v1"
        policy_aliases = {
            "engine-m1-explicit": "vbm-caustic-absolute-gradient-v2",
            "engine-m1-tight-reference-v1": "vbm-caustic-absolute-gradient-v2",
            "vbm-caustic-absolute-gradient-v2": "vbm-caustic-absolute-gradient-v2",
            "vbm-caustic-default-v1": "vbm-caustic-default-v1",
        }
        if c == 0.0 and _vbm_native_contract_available():
            try:
                if prototype.finite_mask == "adaptive":
                    # VBM's adaptive BinaryMag2 branch is available only on
                    # the standard route.  Its custom JVP holds the branch
                    # selected at the primal state only for that gradient call.
                    native_policy = "vbm-caustic-default-v1"
                else:
                    native_policy = policy_aliases[prototype.refinement_policy_id]
            except KeyError as error:
                raise ValueError(f"unsupported vbm refinement policy {prototype.refinement_policy_id!r}") from error
    elif engine == "lcbinint":
        import lcbinint
        import lcbinint._lcbinint as native_module
        commit, digest, build = _runtime_provenance(native_module, source_module=lcbinint)
        if prototype.refinement_policy_id not in {
            "engine-m1-explicit", "engine-m1-tight-reference-v1", "algebraic-critical-events-v2"
        }:
            raise ValueError(f"unsupported lcbinint refinement policy {prototype.refinement_policy_id!r}")
        from lcbinint_jax import cpp_backend
        if hasattr(cpp_backend, "binary_algebraic_boundary_batch_value_jacobian_ffi"):
            critical_events_enabled = getattr(
                native_module._jax_ir,
                "algebraic_critical_events_enabled",
                lambda: False,
            )()
            if not critical_events_enabled and not any(
                float(value) != 0.0 for value in prototype.fixed_limb_darkening
            ):
                raise RuntimeError(
                    "lcbinint uniform-source M1 requires a build with certified "
                    "critical events enabled"
                )
            integrator, native_policy = "lcbinint-algebraic-critical-events-v2", "algebraic-critical-events-v2"
        elif getattr(cpp_backend, "cpp_algebraic_boundary_batch_ffi_available", lambda: False)():
            if prototype.refinement_policy_id == "algebraic-critical-events-v2":
                raise ValueError("the requested critical-event policy requires the integration ABI")
            if prototype.fixed_limb_darkening[1] != 0.0:
                raise ValueError("lcbinint experiment supports uniform or linear limb darkening")
            if not cpp_backend._FFI_ALGEBRAIC_BOUNDARY_BATCH_TARGET.endswith("_v4"):
                raise RuntimeError(
                    "this lcbinint build predates the error-reporting batch FFI; "
                    "reinstall the pinned lcbinint"
                )
            integrator = native_policy = "lcbinint-algebraic-batch-v3"
        else:
            raise RuntimeError("lcbinint needs a CPU build with LCBININT_ENABLE_JAX_FFI=ON")
    else:
        raise ValueError("engine must be 'vbm' or 'lcbinint'")
    return replace(prototype, engine_id=engine, integrator_id=integrator,
                   engine_commit=commit, native_sha256=digest,
                   native_build_id=build, refinement_policy_id=native_policy,
                   native_refinement_policy_id=native_policy)


def _vbm_limb_darkening_api():
    """Return the linear-LD API exposed by a capable autodiff-vbm build."""

    backend = _import_backend("autodiff_vbm")
    forward = getattr(backend, "binary_mag_limb_darkening_from_trajectory", None)
    report = getattr(backend, "limb_darkening_gradient_report", None)
    report_with_route = getattr(
        backend, "limb_darkening_gradient_report_with_route", None
    )
    route_probe = getattr(backend, "limb_darkening_route", None)
    if (
        not callable(forward)
        or not callable(report)
        or not callable(report_with_route)
        or not callable(route_probe)
    ):
        raise RuntimeError(
            "autodiff-vbm linear limb darkening is unavailable in the loaded "
            "build; install the LD-capable autodiff-vbm commit"
        )
    if "finite_mask" not in inspect.signature(forward).parameters:
        raise RuntimeError(
            "the loaded autodiff-vbm LD ABI lacks fixed per-epoch route support; "
            "install the routed LD-capable build"
        )
    return backend, forward, report, report_with_route, route_probe


def _vbm_native_contract_available():
    """Whether the loaded backend still exposes moasarc's old native ABI."""

    backend = _import_backend("autodiff_vbm")
    kernel = getattr(backend, "_kernel", None)
    return all(
        callable(getattr(kernel, name, None))
        for name in ("native_forward_f64_v1", "native_value_jacobian_f64_v1")
    )


def _vbm_public_trajectory_api():
    """Return the public trajectory value/Jacobian API of new VBM builds."""

    backend = _import_backend("autodiff_vbm")
    forward = getattr(backend, "binary_mag_from_trajectory", None)
    report = getattr(backend, "binary_mag_gradient_report", None)
    if not callable(forward) or not callable(report):
        raise RuntimeError(
            "autodiff-vbm exposes neither the legacy M1 ABI nor the public "
            "trajectory API; install a compatible autodiff-vbm build"
        )
    return backend, forward, report


def _vbm_public_trajectory_result(geometry, mask, plan, *, jacobian):
    """Adapt the new public autodiff-vbm trajectory API to M1 diagnostics."""

    import jax.numpy as jnp

    x, y, rho, q, separation = geometry
    _, forward, report = _vbm_public_trajectory_api()
    common = dict(
        tol=plan.value_atol,
        retol=plan.value_rtol,
        finite_mask=mask,
        strict=plan.strict,
    )
    if jacobian:
        A, J = report(x, y, rho, q, separation, **common)
        J = jnp.asarray(J, dtype=jnp.float64)
        value_error = jnp.full_like(A, jnp.nan)
        gradient_error = jnp.full_like(A, jnp.nan)
        status = jnp.where(
            jnp.isfinite(A) & jnp.all(jnp.isfinite(J), axis=-1),
            _STATUS_CODES["OK"],
            jnp.where(
                jnp.isfinite(A),
                _STATUS_CODES["GRAD_UNCERTIFIED"],
                _STATUS_CODES["VALUE_UNCERTIFIED"],
            ),
        ).astype(jnp.int32)
    else:
        A = forward(x, y, rho, q, separation, **common)
        J = jnp.full((x.shape[0], 5), jnp.nan, dtype=jnp.float64)
        value_error = jnp.full_like(A, jnp.nan)
        gradient_error = jnp.full_like(A, jnp.nan)
        status = jnp.where(
            jnp.isfinite(A), _STATUS_CODES["OK"], _STATUS_CODES["VALUE_UNCERTIFIED"]
        ).astype(jnp.int32)

    method = (
        jnp.full(x.shape, 2, dtype=jnp.int32)
        if mask is None
        else jnp.where(
            jnp.asarray(mask, dtype=bool),
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
    )
    fallback = jnp.zeros(x.shape, dtype=jnp.bool_)
    refinement = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int64)
    roots = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int64)
    lens = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int64)
    metadata = {
        "engine_id": "vbm",
        "integrator_id": plan.integrator_id,
        "engine_commit": plan.engine_commit,
        "strict": plan.strict,
        "warn_on_uncertified": plan.warn_on_uncertified,
        "source_commit": plan.engine_commit,
        "native_build_id": plan.native_build_id,
        "native_sha256": plan.native_sha256,
        "abi_version": "m1-public-f64-v1",
        "plan_hash": plan.plan_hash(),
        "dtype": "float64",
        "refinement_policy_id": plan.refinement_policy_id,
        "native_refinement_policy_id": plan.native_refinement_policy_id,
        "coordinate_contract": "moasarc-vbm-com-v1",
        "geometry_order": list(_GEOMETRY_ORDER),
        "physical_order": list(_PHYSICAL_ORDER),
        "fixed_limb_darkening": list(plan.fixed_limb_darkening),
        "status_codes": _STATUS_CODES,
        "point_method_code": 0,
        "finite_method_code": 1,
        "adaptive_method_code": 2,
        "unavailable_integer_sentinel": int(_UNAVAILABLE),
        "available_diagnostic_fields": ["gradient_error"],
        "available_error_fields": ["gradient_error"],
    }
    if plan.warn_on_uncertified:
        if _is_tracer(status):
            def report_status(codes):
                jax.debug.callback(
                    lambda value: _warn_numerical_status("vbm", value), codes
                )
            jax.lax.cond(
                jnp.any(status != 0), report_status, lambda codes: None, status
            )
        else:
            _warn_numerical_status("vbm", status)
    return NativeM1Result(
        A,
        J,
        value_error,
        gradient_error,
        status,
        method,
        {
            "refinement_level": refinement,
            "fallback_used": fallback,
            "root_solve_count": roots,
            "lens_evaluation_count": lens,
        },
        fallback,
        refinement,
        metadata,
    )


def _trajectory_kernel(t0, tE, u0, alpha, times):
    """One shared compiled arithmetic boundary for public VBM coordinates."""
    import jax
    import jax.numpy as jnp
    def epoch(time):
        tau = (time - t0) / tE
        x = u0 * jnp.sin(alpha) - tau * jnp.cos(alpha)
        y = -u0 * jnp.cos(alpha) - tau * jnp.sin(alpha)
        return x, y, tau
    # A scalar loop body fixes arithmetic across N=1 and vector shapes. This
    # is only coordinate packing; magnification remains one full-curve FFI.
    # A repeated terminal epoch keeps N=1 from being simplified to a distinct
    # scalar lowering. It is removed before the native magnification call.
    packed = jax.lax.map(epoch, jnp.concatenate((times, times[-1:])))
    return tuple(v[:-1] for v in packed)


def _trajectory(values, times):
    import jax
    t0, tE, u0, alpha, s, q, rho = _physical_array(values)
    # Eager and enclosing-jit callers use this same lowered calculation.  This
    # prevents an eager host expression and XLA's fused expression from
    # producing adjacent but non-bit-identical packed coordinates.
    x, y, tau = jax.jit(_trajectory_kernel)(t0, tE, u0, alpha, times)
    return x, y, s, q, rho, tau, alpha, u0, tE


def _vbm_limb_darkening_result(geometry, plan, *, jacobian):
    """Evaluate linear LD through VBM's one-call route dispatcher.

    The native handler owns point -> hexadecapole -> finite selection.  moasarc
    only removes the fixed limb-profile lane from the public geometry Jacobian.
    """

    import jax
    import jax.numpy as jnp

    x, y, rho, q, separation = geometry
    c, d = plan.fixed_limb_darkening
    if d != 0.0:
        raise ValueError(
            "autodiff-vbm linear limb darkening requires fixed_limb_darkening=(c, 0)"
        )
    _, forward, _report, report_with_route, route_probe = _vbm_limb_darkening_api()
    mask = plan.finite_mask
    if isinstance(mask, str):
        branch_mode = None if mask == "adaptive" else jnp.full(
            x.shape,
            1 if mask == "all_true" else 0,
            dtype=jnp.int32,
        )
    else:
        mask_array = jnp.asarray(mask, dtype=bool)
        if mask_array.shape != x.shape:
            raise ValueError("finite_mask must have the same shape as the trajectory")
        branch_mode = jnp.where(
            mask_array,
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
    coefficient = jnp.asarray(c, dtype=jnp.float64)
    native_kwargs = dict(
        tol=plan.value_atol,
        retol=plan.value_rtol,
        branch_mode=branch_mode,
    )
    if jacobian:
        A, J6, method = report_with_route(
            x, y, rho, q, separation, coefficient, **native_kwargs
        )
        J = J6[:, :5]
        value_error = jnp.full_like(A, jnp.nan)
        gradient_error = jnp.full_like(A, jnp.nan)
        status = jnp.where(
            jnp.isfinite(A) & jnp.all(jnp.isfinite(J), axis=-1),
            _STATUS_CODES["OK"],
            jnp.where(
                jnp.isfinite(A),
                _STATUS_CODES["GRAD_UNCERTIFIED"],
                _STATUS_CODES["VALUE_UNCERTIFIED"],
            ),
        ).astype(jnp.int32)
    else:
        A, method = route_probe(
            x, y, rho, q, separation, coefficient, **native_kwargs
        )
        J = jnp.full((x.shape[0], 5), jnp.nan, dtype=jnp.float64)
        value_error = jnp.full_like(A, jnp.nan)
        gradient_error = jnp.full_like(A, jnp.nan)
        status = jnp.where(
            jnp.isfinite(A), _STATUS_CODES["OK"], _STATUS_CODES["VALUE_UNCERTIFIED"]
        ).astype(jnp.int32)

    method = jnp.asarray(method, dtype=jnp.int32)
    fallback = jnp.zeros(x.shape, dtype=jnp.bool_)
    refinement = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int64)
    roots = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int64)
    lens = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int64)
    metadata = {
        "engine_id": "vbm",
        "integrator_id": plan.integrator_id,
        "engine_commit": plan.engine_commit,
        "strict": plan.strict,
        "warn_on_uncertified": plan.warn_on_uncertified,
        "source_commit": plan.engine_commit,
        "native_build_id": plan.native_build_id,
        "native_sha256": plan.native_sha256,
        "abi_version": "m1-linear-limb-f64-v3",
        "plan_hash": plan.plan_hash(),
        "dtype": "float64",
        "refinement_policy_id": plan.refinement_policy_id,
        "native_refinement_policy_id": plan.native_refinement_policy_id,
        "coordinate_contract": "moasarc-vbm-com-v1",
        "geometry_order": list(_GEOMETRY_ORDER),
        "physical_order": list(_PHYSICAL_ORDER),
        "fixed_limb_darkening": list(plan.fixed_limb_darkening),
        "route_selection": (
            "vbm-native-point-hexadecapole-finite-per-primal"
            if isinstance(mask, str) and mask == "adaptive"
            else "explicit-mask"
        ),
        "status_codes": _STATUS_CODES,
        "point_method_code": 0,
        "hexadecapole_method_code": 1,
        "finite_method_code": 2,
        "unavailable_integer_sentinel": int(_UNAVAILABLE),
        "available_diagnostic_fields": ["gradient_error"],
        "available_error_fields": ["gradient_error"],
    }
    if plan.warn_on_uncertified:
        if _is_tracer(status):
            def report_status(codes):
                jax.debug.callback(
                    lambda value: _warn_numerical_status("vbm", value), codes
                )
            jax.lax.cond(
                jnp.any(status != 0), report_status, lambda codes: None, status
            )
        else:
            _warn_numerical_status("vbm", status)
    return NativeM1Result(
        A,
        J,
        value_error,
        gradient_error,
        status,
        method,
        {
            "refinement_level": refinement,
            "fallback_used": fallback,
            "root_solve_count": roots,
            "lens_evaluation_count": lens,
        },
        fallback,
        refinement,
        metadata,
    )


def _lcbinint_experiment_geometry(geometry, plan, *, jacobian):
    """Adapt the experiment CPU ABI: native columns are x, y, s, q, rho."""
    import jax.numpy as jnp
    from lcbinint_jax import cpp_backend as backend

    x, y, rho, q, separation = geometry
    mask = plan.finite_mask
    if isinstance(mask, str):
        finite = np.full(x.shape, mask != "all_false")
    else:
        finite = np.asarray(mask, dtype=bool)
    value = jnp.zeros_like(x)
    value_error = jnp.full_like(x, jnp.nan)
    gradient_error = jnp.full_like(x, jnp.nan)
    gradient = jnp.full((x.size, 5), jnp.nan)
    status = jnp.zeros(x.shape, dtype=jnp.int32)
    method = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int32)
    backend._register_algebraic_boundary_batch_ffi()
    target = (backend._FFI_ALGEBRAIC_BOUNDARY_BATCH_JACOBIAN_TARGET if jacobian
              else backend._FFI_ALGEBRAIC_BOUNDARY_BATCH_TARGET)
    # The native ABI rejects a non-physical batch outright. Traced inputs are
    # not validated eagerly, so swap invalid rows for a harmless geometry and
    # report them as INVALID_INPUT instead.
    separation = jnp.broadcast_to(separation, x.shape)
    scalar_ok = jnp.isfinite(q) & (q > 0) & jnp.isfinite(rho) & (rho >= 0)
    invalid = ~(scalar_ok & jnp.isfinite(x) & jnp.isfinite(y)
                & jnp.isfinite(separation) & (separation > 0))
    x = jnp.where(invalid, 10.0, x)
    y = jnp.where(invalid, 10.0, y)
    separation = jnp.where(invalid, 1.0, separation)
    q = jnp.where(scalar_ok, q, 1.0)
    rho = jnp.where(scalar_ok, rho, 1.0e-3)
    for use_radius in (False, True):
        indices = np.flatnonzero(finite == use_radius)
        if not indices.size:
            continue
        # The native ABI takes one radius per call and permits s(t).
        idx = slice(None) if indices.size == x.size else indices
        result = backend._algebraic_boundary_batch_call(
            target, -x[idx], -y[idx], separation[idx],
            1.0 / q, rho if use_radius else jnp.zeros_like(rho),
            *plan.fixed_limb_darkening, plan.value_atol, plan.value_rtol,
            include_jacobian=jacobian,
        )
        magnification, converged, certified, integrated = result[:4]
        valid = converged & (~integrated | certified) & jnp.isfinite(magnification)
        value = value.at[idx].set(magnification)
        # Point and multipole approximations to a finite disk both count as
        # finite-source evaluations; the ABI does not tell them apart.
        method = method.at[idx].set(2 if use_radius else 1)
        if jacobian:
            jac, v_err, g_err, reliable = result[4:8]
            dx, dy, ds, dq, drho = jac.T
            ex, ey, es, eq, erho = g_err.T
            # Map native columns x, y, s, q', rho to the public x, y, rho, q, s.
            mapped = jnp.stack(
                (ex, ey, erho if use_radius else jnp.zeros_like(erho), eq / q**2, es), axis=1
            )
            g_max = jnp.max(mapped, axis=1)
            gradient = gradient.at[idx].set(jnp.stack(
                (-dx, -dy, drho if use_radius else jnp.zeros_like(drho), -dq / q**2, ds), axis=1
            ))
            gradient_error = gradient_error.at[idx].set(jnp.where(reliable, g_max, jnp.nan))
            # NaN means the route does not estimate its derivative error.
            ok = reliable & ~(g_max > plan.gradient_atol)
        else:
            v_err = result[4]
        # No float64 value is better than its own rounding, so an exact
        # route still reports that floor; a tighter budget must reject it.
        v_err = jnp.maximum(v_err, jnp.finfo(jnp.float64).eps * jnp.abs(magnification))
        budget = jnp.maximum(plan.value_atol, plan.value_rtol * jnp.abs(magnification))
        valid = valid & ~(v_err > budget)
        ok = valid & ok if jacobian else valid
        value_error = value_error.at[idx].set(v_err)
        status = status.at[idx].set(jnp.where(
            ok, _STATUS_CODES["OK"],
            jnp.where(valid, _STATUS_CODES["GRAD_UNCERTIFIED"],
                      _STATUS_CODES["VALUE_UNCERTIFIED"])))
    status = jnp.where(invalid, _STATUS_CODES["INVALID_INPUT"], status)
    value = jnp.where(invalid, jnp.nan, value)
    gradient = jnp.where(invalid[:, None], jnp.nan, gradient)
    value_error = jnp.where(invalid, jnp.nan, value_error)
    gradient_error = jnp.where(invalid, jnp.nan, gradient_error)
    if plan.strict:
        value = jnp.where(status == _STATUS_CODES["VALUE_UNCERTIFIED"], jnp.nan, value)
        gradient = jnp.where(status[:, None] == 0, gradient, jnp.nan)
    unavailable = jnp.full(x.shape, _UNAVAILABLE, dtype=jnp.int32)
    fallback = jnp.zeros_like(x, dtype=bool)
    return (value, value_error, gradient_error, status, method, unavailable, unavailable,
            unavailable, fallback, gradient)


class NativeM1Batch:
    """Adapter-owned public-to-native pack/scatter boundary for M1."""
    @staticmethod
    def _run(engine, physical, times, plan, *, jacobian):
        import jax.numpy as jnp
        _require_cpu_x64()
        plan = EvaluationPlan.coerce(plan)
        if plan.engine_id != engine or not plan.engine_commit:
            plan = _resolve_plan(engine, plan)
        _eager_validate_physical(physical)
        # numpy validation is intentionally only for concrete user inputs.
        if not _is_tracer(times):
            checked = plan.validate_inputs(times)
            if not np.all(np.isfinite(checked.times)):
                raise ValueError("times must be finite")
            mask = (
                None
                if checked.finite_mask is None
                else jnp.asarray(checked.finite_mask)
            )
            times = jnp.asarray(checked.times, dtype=jnp.float64)
        else:
            times = jnp.asarray(times, dtype=jnp.float64)
            if plan.finite_mask == "adaptive":
                mask = None
            else:
                mask = jnp.asarray(
                    plan.finite_mask
                    if not isinstance(plan.finite_mask, str)
                    else np.full(times.shape, plan.finite_mask == "all_true", bool),
                    dtype=bool,
                )
        x, y, s, q, rho, *_ = _trajectory(physical, times)
        separation = jnp.broadcast_to(s, times.shape)
        return NativeM1Batch._run_geometry(engine, (x, y, rho, q, separation), mask, plan, jacobian=jacobian)

    @staticmethod
    def _run_geometry(engine, geometry, mask, plan, *, jacobian):
        """Internal geometry-only ABI; no orbital parameters cross this boundary."""
        import jax.numpy as jnp
        x, y, rho, q, separation = geometry
        times = x  # shape only
        if engine == "vbm" and any(float(value) != 0.0 for value in plan.fixed_limb_darkening):
            return _vbm_limb_darkening_result(geometry, plan, jacobian=jacobian)
        if engine == "vbm":
            if plan.finite_mask == "adaptive":
                return _vbm_public_trajectory_result(
                    geometry, None, plan, jacobian=jacobian
                )
            if not _vbm_native_contract_available():
                return _vbm_public_trajectory_result(
                    geometry, mask, plan, jacobian=jacobian
                )
            from autodiff_vbm import _kernel
            native = _kernel.native_value_jacobian_f64_v1 if jacobian else _kernel.native_forward_f64_v1
            output = native(x, y, rho, q, separation, tol=plan.value_atol,
                            retol=plan.value_rtol,
                            finite_mask=mask, strict=plan.strict,
                            refinement_policy_id=plan.native_refinement_policy_id)
            if jacobian:
                A, J, ve, status, method, diag = output
            else:
                A, ve, status, method, diag = output; J = jnp.full((times.size, 5), jnp.nan)
            ge = jnp.full(times.shape, jnp.nan)
            refinement, fallback, roots, lens = (diag[:, i] for i in range(4))
            integrator, point_method, finite_method = plan.integrator_id, 0, 1
        elif engine == "lcbinint":
            from lcbinint_jax import cpp_backend
            if plan.integrator_id == "lcbinint-algebraic-batch-v3":
                A, ve, ge, status, method, refinement, roots, lens, fallback, J = (
                    _lcbinint_experiment_geometry(geometry, plan, jacobian=jacobian)
                )
            else:
                native = (cpp_backend.binary_algebraic_boundary_batch_value_jacobian_ffi if jacobian
                          else cpp_backend.binary_algebraic_boundary_batch_ffi)
                # lcbinint algebraic geometry is (-x, -y, 1/q), unlike the public VBM frame.
                output = native(-x, -y, separation, rho, 1.0 / q, finite_mask=mask,
                                limb_c=plan.fixed_limb_darkening[0], limb_d=plan.fixed_limb_darkening[1],
                                value_atol=plan.value_atol, value_rtol=plan.value_rtol,
                                gradient_atol=plan.gradient_atol, strict=plan.strict,
                                refinement_policy_id=plan.native_refinement_policy_id, fallback_policy_id="none")
                A, ve, ge, status, method, refinement, roots, lens, fallback, J = output
                if not jacobian: J = jnp.full((times.size, 5), jnp.nan)
                # Scatter native [-x,-y,rho,1/q,s] Jacobian back to public geom.
                if jacobian:
                    J = J.at[:, 0].set(-J[:, 0]).at[:, 1].set(-J[:, 1]).at[:, 3].set(-J[:, 3] / (q * q))
            integrator, point_method, finite_method = plan.integrator_id, 1, 2
        else:
            raise ValueError("engine must be 'vbm' or 'lcbinint'")
        sentinel = jnp.asarray(jnp.iinfo(roots.dtype).min, dtype=roots.dtype)
        roots = jnp.where(roots == sentinel, _UNAVAILABLE, roots)
        lens = jnp.where(lens == sentinel, _UNAVAILABLE, lens)
        available = []
        if not _is_tracer(roots) and np.any(np.asarray(roots) != _UNAVAILABLE): available.append("root_solve_count")
        if not _is_tracer(lens) and np.any(np.asarray(lens) != _UNAVAILABLE): available.append("lens_evaluation_count")
        metadata = {"engine_id": engine, "integrator_id": integrator, "engine_commit": plan.engine_commit,
                    "strict": plan.strict, "warn_on_uncertified": plan.warn_on_uncertified,
                    "source_commit": plan.engine_commit, "native_build_id": plan.native_build_id, "native_sha256": plan.native_sha256, "abi_version": (plan.integrator_id if plan.integrator_id == "lcbinint-algebraic-batch-v3" else "m1-native-f64-v1"),
                    "plan_hash": plan.plan_hash(), "dtype": "float64",
                    "refinement_policy_id": plan.refinement_policy_id,
                    "native_refinement_policy_id": plan.native_refinement_policy_id,
                    "coordinate_contract": "moasarc-vbm-com-v1", "geometry_order": list(_GEOMETRY_ORDER),
                    "physical_order": list(_PHYSICAL_ORDER), "fixed_limb_darkening": list(plan.fixed_limb_darkening),
                    "status_codes": _STATUS_CODES, "point_method_code": point_method,
                    "finite_method_code": finite_method, "unavailable_integer_sentinel": int(_UNAVAILABLE),
                    "available_diagnostic_fields": available + ["value_error", "gradient_error"],
                    "available_error_fields": ["value_error", "gradient_error"]}
        if plan.warn_on_uncertified:
            if _is_tracer(status):
                import jax
                def report(codes):
                    jax.debug.callback(lambda value: _warn_numerical_status(engine, value), codes)
                jax.lax.cond(jnp.any(status != 0), report, lambda codes: None, status)
            else:
                _warn_numerical_status(engine, status)
        return NativeM1Result(A, J, ve, ge, status, method,
                              {"refinement_level": refinement, "fallback_used": fallback,
                               "root_solve_count": roots, "lens_evaluation_count": lens},
                              fallback, refinement, metadata)

    @staticmethod
    def forward_f64_v1(engine, physical, times, plan):
        return NativeM1Batch._run(engine, physical, times, plan, jacobian=False)

    @staticmethod
    def value_jacobian_f64_v1(engine, physical, times, plan):
        return NativeM1Batch._run(engine, physical, times, plan, jacobian=True)


class _CompiledM1Curve:
    def __init__(self, engine, physical, times, plan):
        self.engine, self.physical, self.times, self.plan = engine, dict(physical), times, EvaluationPlan.coerce(plan)
        _eager_validate_physical(self.physical)
        if not hasattr(times, "aval"):
            self.plan.validate_inputs(times)

    def native(self, jacobian=True):
        return (NativeM1Batch.value_jacobian_f64_v1 if jacobian else NativeM1Batch.forward_f64_v1)(self.engine, self.physical, self.times, self.plan)

    def value(self):
        """Value path with an explicit JVP that switches to the Jacobian ABI."""
        import jax
        import jax.numpy as jnp
        engine, times, plan = self.engine, self.times, self.plan

        @jax.custom_jvp
        def value_target(epoch_times, *theta):
            values = dict(zip(_PHYSICAL_ORDER, theta))
            return NativeM1Batch.forward_f64_v1(engine, values, epoch_times, plan).A

        @value_target.defjvp
        def value_target_jvp(primals, tangents):
            epoch_times, *theta = primals
            time_tangent, *theta_tangents = tangents
            values = dict(zip(_PHYSICAL_ORDER, theta))
            result = NativeM1Batch.value_jacobian_f64_v1(engine, values, epoch_times, plan)
            _, J_phys, _ = _physical_jacobian(result, values, epoch_times)
            tangent = jnp.sum(J_phys * jnp.stack(theta_tangents), axis=1)
            # Times must be explicit JVP inputs, not captured outer tracers:
            # runtime reporting effects otherwise leak across nested JIT/JVP.
            dA_dt = -(result.J_geom[:, 0] * jnp.cos(values['alpha'])
                      + result.J_geom[:, 1] * jnp.sin(values['alpha'])) / values['tE']
            tangent = tangent + dA_dt * time_tangent
            return result.A, tangent
        return value_target(jnp.asarray(times,dtype=jnp.float64), *_physical_array(self.physical))
    def metadata(self):
        abi_version = (
            self.plan.integrator_id if self.plan.integrator_id == "lcbinint-algebraic-batch-v3" else
            "m1-linear-limb-f64-v3"
            if any(float(value) != 0.0 for value in self.plan.fixed_limb_darkening)
            else "m1-public-f64-v1"
            if self.engine == "vbm" and not _vbm_native_contract_available()
            else "m1-native-f64-v1"
        )
        limb_darkened_vbm = self.engine == "vbm" and any(
            float(value) != 0.0 for value in self.plan.fixed_limb_darkening
        )
        method_codes = (
            {
                "point_method_code": 0,
                "hexadecapole_method_code": 1,
                "finite_method_code": 2,
            }
            if limb_darkened_vbm
            else {
                "point_method_code": 0 if self.engine == "vbm" else 1,
                "finite_method_code": 1 if self.engine == "vbm" else 2,
            }
        )
        return self.plan.identity() | {"plan_hash": self.plan.plan_hash(),
                                      "source_commit": self.plan.engine_commit,
                                      "abi_version": abi_version,
                                      "physical_order": list(_PHYSICAL_ORDER),
                                      "geometry_order": list(_GEOMETRY_ORDER),
                                      "status_codes": dict(_STATUS_CODES),
                                      "unavailable_integer_sentinel": _UNAVAILABLE,
                                      "warn_on_uncertified": self.plan.warn_on_uncertified} | method_codes
    def lowered_native_call_counts(self, mode):
        import jax
        if mode == "ordinary":
            lowered = jax.jit(lambda: self.value()).lower()
        elif mode == "jvp":
            def probe(t0):
                values = dict(self.physical); values["t0"] = t0
                return jax.jvp(lambda x: _CompiledM1Curve(self.engine, {**values, "t0": x}, self.times, self.plan).value(), (t0,), (1.0,))[0]
            lowered = jax.jit(probe).lower(_physical_array(self.physical)[0])
        else:
            raise ValueError("mode must be ordinary or jvp")
        text = str(lowered.compiler_ir())
        # Count the actual lowered custom-call target names, never a declared
        # expectation.  The two dependency ABIs deliberately use stable names.
        if self.engine == "vbm" and any(
            float(value) != 0.0 for value in self.plan.fixed_limb_darkening
        ):
            forward_name = "autodiff_vbm_limb_batch_f64_v2"
            jacobian_name = "autodiff_vbm_limb_batch_jacobian_f64_v2"
        elif self.engine == "vbm" and not _vbm_native_contract_available():
            forward_name = "autodiff_vbm_batch_f64_v1"
            jacobian_name = "autodiff_vbm_batch_jacobian_f64_v1"
        elif self.plan.integrator_id == "lcbinint-algebraic-batch-v3":
            from lcbinint_jax import cpp_backend
            forward_name = cpp_backend._FFI_ALGEBRAIC_BOUNDARY_BATCH_TARGET
            jacobian_name = cpp_backend._FFI_ALGEBRAIC_BOUNDARY_BATCH_JACOBIAN_TARGET
        else:
            deep = self.plan.native_refinement_policy_id == "vbm-caustic-absolute-gradient-v2"
            forward_name = (("autodiff_vbm_contract_forward_deep_policy_f64_v1" if deep
                             else "autodiff_vbm_contract_forward_f64_v1") if self.engine == "vbm"
                            else "lcbinint_algebraic_boundary_batch_f64_v1")
            jacobian_name = (("autodiff_vbm_contract_value_jacobian_deep_policy_f64_v1" if deep
                              else "autodiff_vbm_contract_value_jacobian_f64_v1") if self.engine == "vbm"
                             else "lcbinint_algebraic_boundary_batch_value_jacobian_f64_v1")
        return {"forward": text.count(forward_name), "jacobian": text.count(jacobian_name)}
    def value_jacobian(self):
        result = self.native(True)
        A, J, diagnostics = _physical_jacobian(result, self.physical, self.times)
        return A, J, diagnostics


def _physical_jacobian(result, physical, times):
        """Scatter a public geometry row through trajectory derivatives."""
        import jax.numpy as jnp
        x, y, s, q, rho, tau, alpha, u0, tE = _trajectory(physical, jnp.asarray(times, dtype=jnp.float64))
        c, sn = jnp.cos(alpha), jnp.sin(alpha)
        dx = jnp.stack((jnp.full_like(tau, c/tE), tau*c/tE, jnp.full_like(tau, sn), u0*c+tau*sn, jnp.zeros_like(tau), jnp.zeros_like(tau), jnp.zeros_like(tau)), 1)
        dy = jnp.stack((jnp.full_like(tau, sn/tE), tau*sn/tE, jnp.full_like(tau, -c), u0*sn-tau*c, jnp.zeros_like(tau), jnp.zeros_like(tau), jnp.zeros_like(tau)), 1)
        J = result.J_geom[:, :1] * dx + result.J_geom[:, 1:2] * dy
        J = J.at[:, 4].add(result.J_geom[:, 4]).at[:, 5].add(result.J_geom[:, 3]).at[:, 6].add(result.J_geom[:, 2])
        return result.A, J, result.metadata | {"physical_order": list(_PHYSICAL_ORDER)}


def compile_m1_curve(engine, physical, times, plan, *, tangent_ld=None):
    selected = Engine(engine).resolve(LimbDarkening(*EvaluationPlan.coerce(plan).fixed_limb_darkening))
    plan = EvaluationPlan.coerce(plan)
    if plan.engine_id != selected or not plan.engine_commit:
        plan = _resolve_plan(selected, plan)
    if tangent_ld is not None and any(float(x) != 0.0 for x in tangent_ld):
        raise NotImplementedError("limb-darkening tangents are unsupported by M1 v1")
    return _CompiledM1Curve(selected, physical, times, plan)


@dataclass(frozen=True)
class Engine:
    """Select a magnification implementation without exposing its API.

    ``auto`` chooses ``lcbinint``, which the base installation builds.
    ``vbm`` needs the separately installed autodiff-vbm package and is used
    only when requested by name.  The choice is made once when a likelihood
    is built and therefore cannot change inside an HMC trajectory.
    """

    name: str = "auto"

    def __post_init__(self):
        name = str(self.name).lower().replace("autodiff-vbm", "vbm")
        if name not in _ENGINE_NAMES:
            raise ValueError("engine must be 'auto', 'vbm', or 'lcbinint'")
        object.__setattr__(self, "name", name)

    def resolve(self, limb_darkening=None):
        limb_darkening = limb_darkening or LimbDarkening.none()
        if not isinstance(limb_darkening, LimbDarkening):
            raise TypeError("limb_darkening must be moasarc.LimbDarkening")
        selected = "lcbinint" if self.name == "auto" else self.name
        if selected == "vbm" and limb_darkening.d != 0.0:
            raise ValueError(
                "autodiff-vbm currently supports only linear limb darkening "
                "with d=0; choose engine='lcbinint' for two-coefficient profiles"
            )
        return selected

    def curve(self, *, limb_darkening=None, microlensing=None, numerics=None, _geometry=None):
        limb_darkening = limb_darkening or LimbDarkening.none()
        microlensing = microlensing or MicrolensModel()
        numerics = Numerics() if numerics is None else numerics
        if not isinstance(numerics, Numerics):
            raise TypeError("numerics must be a Numerics instance")
        selected = self.resolve(limb_darkening)
        if microlensing.lens == "single":
            if selected != "lcbinint":
                raise ValueError("single lens requires engine='lcbinint'")
            if _geometry is None:
                from ._geometry import PreparedGeometry
                _geometry = PreparedGeometry(microlensing, point=numerics.finite_source == "point")
            return _SingleLensCurve(_geometry, limb_darkening, numerics)
        prototype = _public_plan(numerics, limb_darkening)
        if prototype is not None:
            if selected == "vbm" and (
                set(numerics._engine_options()) - {"tol", "reltol"}
            ):
                raise ValueError(
                    "lcbinint-only controls cannot configure vbm; use "
                    "dataset-specific numerics"
                )
            if _geometry is None:
                from ._geometry import PreparedGeometry
                _geometry = PreparedGeometry(microlensing)
            return _BatchCurve(
                selected,
                _resolve_plan(selected, prototype),
                _geometry,
                preparation_policy=numerics.execution,
                preparation_options=numerics,
            )
        if _requires_geometry_batch(microlensing):
            # The legacy single-curve adapters only know the seven static M1
            # coordinates.  Higher-order effects must cross the prepared
            # geometry boundary so parallax/orbital parameters are included
            # in the same JAX target and native geometry ABI.  Do not silently
            # discard legacy/adaptive controls: ask the caller to select the
            # explicit finite/point batch route instead.
            raise ValueError(
                "parallax, orbital motion, and xallarap require "
                "Numerics(execution='batch' or 'prepared') with "
                "finite_source='finite', 'adaptive', or 'point'"
            )
        _require_static_binary_single(microlensing, selected)
        if selected == "vbm" and (set(numerics._engine_options()) - {"tol", "reltol"}):
            raise ValueError("lcbinint-only controls cannot configure vbm; use dataset-specific numerics")
        if selected == "lcbinint" and (numerics.finite_source == "point" or numerics.grad_tol is not None):
            raise ValueError("lcbinint point/grad_tol controls require execution='batch'")
        if selected == "vbm":
            return _VbmCurve(microlensing, numerics, limb_darkening)
        return _LcbinintCurve(microlensing, numerics, limb_darkening)

    def magnification(
        self, times, values, *, limb_darkening=None, microlensing=None, numerics=None
    ):
        return self.curve(
            limb_darkening=limb_darkening,
            microlensing=microlensing,
            numerics=numerics,
        ).magnification(times, values)


def _public_plan(numerics, limb_darkening):
    """Resolve public controls once, never silently discard conflicting options."""
    legacy_options = set(numerics._engine_options()) - {"tol", "reltol"}
    preparing = numerics.execution == "prepared"
    # Adaptive VBM routing is a valid differentiable target: the native value
    # call selects BinaryMag2's branch at the current primal state, while its
    # custom JVP treats that discrete branch as a stopped-gradient control for
    # the corresponding derivative call.  Do not demote it to the legacy
    # compatibility adapter.
    legacy = numerics.execution == "legacy" or (
        numerics.execution == "auto" and numerics.evaluation_plan is None
        and legacy_options)
    if legacy:
        if numerics.evaluation_plan is not None:
            raise ValueError("evaluation_plan cannot be combined with execution='legacy'")
        if numerics.strict is not None or numerics.warn_on_uncertified is not None:
            raise ValueError("strict/warn_on_uncertified require execution='batch'")
        return None
    if legacy_options and not preparing:
        raise ValueError("legacy-only numerical options cannot configure batch execution: "
                         + ", ".join(sorted(legacy_options)))
    overrides = {"value_atol": numerics.tol, "value_rtol": numerics.reltol,
                 "gradient_atol": numerics.grad_tol, "strict": numerics.strict,
                 "warn_on_uncertified": numerics.warn_on_uncertified}
    if numerics.evaluation_plan is not None:
        plan = EvaluationPlan.coerce(numerics.evaluation_plan)
        for name, value in overrides.items():
            if value is not None and value != getattr(plan, name):
                raise ValueError(f"Numerics conflicts with evaluation_plan.{name}; configure it once")
        if numerics.finite_source not in {"finite", "adaptive"}:
            raise ValueError("evaluation_plan owns finite_mask; do not also set finite_source")
        if plan.fixed_limb_darkening != (limb_darkening.c, limb_darkening.d):
            raise ValueError("EvaluationPlan fixed_limb_darkening must match dataset limb darkening")
        return plan
    return EvaluationPlan(**{key: value for key, value in overrides.items() if value is not None},
                          fixed_limb_darkening=(limb_darkening.c, limb_darkening.d),
                          finite_mask=(
                              "all_false" if numerics.finite_source == "point"
                              else "adaptive" if numerics.finite_source == "adaptive"
                              else "all_true"
                          ))


_LCBININT_PIPELINE_BUCKETS = (16, 24, 32, 40, 50, 64, 80, 100, 128, 160, 200, 256, 320, 400)
# Keep the ordinary trajectory's XLA/FFI working set bounded for real survey
# light curves.  The native pipeline has one masked ladder per calibrated
# source-bin bucket; tracing a 10--50k-row light curve as one array can retain
# every ladder buffer at once and consume hundreds of GB.  Chunking is a
# numerical no-op (the route decision is still made per epoch) and leaves the
# public curve/target API unchanged.
_LCBININT_PIPELINE_CHUNK_SIZE = 256


def _lcbinint_pipeline_max_source_bins(options):
    """Choose a calibrated ceiling for the ordinary finite-source pipeline.

    The algebraic critical-event ABI is intentionally strict and may return a
    missing value when its root certificate cannot be completed.  The ordinary
    lcbinint pipeline has its own point/multipole/inverse-ray route selection
    and is the value-producing fallback for the high-level curve adapter.
    """

    requested = getattr(options, "max_source_bins", None)
    if requested is None:
        requested = getattr(options, "source_bins", None)
    if requested is None or requested == "auto":
        return _LCBININT_PIPELINE_BUCKETS[-1]
    requested = max(2, int(requested))
    for bucket in _LCBININT_PIPELINE_BUCKETS:
        if bucket >= requested:
            return bucket
    return _LCBININT_PIPELINE_BUCKETS[-1]


def _ordinary_lcbinint_pipeline_result(
    geometry,
    plan,
    options,
    *,
    dynamic_separation,
    limb_darkening=(0.0, 0.0),
):
    """Evaluate a source through lcbinint's ordinary routed pipeline.

    This route is differentiable and has a stopped-gradient support/convergence
    decision.  It is deliberately kept above ``NativeM1Batch``: callers that
    ask for the low-level algebraic certificate still receive that ABI's exact
    status/NaN contract, while model likelihoods get a finite value whenever
    the ordinary point/hexadecapole/inverse-ray pipeline converges.  The
    route is selected independently for every epoch by lcbinint; moasarc does
    not force all limb-darkened epochs through finite-source integration.
    """

    import jax
    import jax.numpy as jnp
    from lcbinint_jax.trajectory import binary_magnification_native_pipeline_trajectory
    from lcbinint_jax.types import TrajectoryMagnificationResult

    x, y, rho, q, separation = geometry
    limb_c, limb_d = (float(limb_darkening[0]), float(limb_darkening[1]))
    if limb_d == 0.0 and limb_c == 0.0:
        moment_mode = "uniform"
    elif limb_d == 0.0:
        moment_mode = "linear"
    else:
        moment_mode = "two_coefficient"
    if not dynamic_separation:
        separation = separation[0] if getattr(separation, "ndim", 0) != 0 else separation

    def evaluate_chunk(chunk_x, chunk_y, chunk_separation):
        return binary_magnification_native_pipeline_trajectory(
            chunk_x,
            chunk_y,
            chunk_separation,
            q,
            rho,
            limb_c,
            limb_d,
            absolute_tolerance=plan.value_atol,
            relative_tolerance=plan.value_rtol,
            maximum_source_bins=_lcbinint_pipeline_max_source_bins(options),
            moment_mode=moment_mode,
        )

    def apply_explicit_mask(result):
        """Honor a mixed fixed mask without changing the traced batch shape."""

        mask_spec = plan.finite_mask
        if isinstance(mask_spec, str) or bool(np.all(np.asarray(mask_spec, dtype=bool))):
            return result
        finite_mask = jnp.asarray(mask_spec, dtype=jnp.bool_)
        if finite_mask.shape != x.shape:
            raise ValueError("finite_mask must have the same shape as the trajectory")
        from lcbinint_jax.multipole import binary_point_source_magnification

        point_separation = jnp.broadcast_to(separation, x.shape)
        point = jax.vmap(
            lambda sx, sy, ss: binary_point_source_magnification(
                sx, sy, ss, q
            ).magnification
        )(x, y, point_separation)
        return result._replace(
            magnification=jnp.where(finite_mask, result.magnification, point),
            method=jnp.where(finite_mask, result.method, 4),
            estimated_error=jnp.where(finite_mask, result.estimated_error, 0.0),
            support_valid=jnp.where(finite_mask, result.support_valid, True),
            value_converged=jnp.where(finite_mask, result.value_converged, True),
            used_multipole=jnp.where(finite_mask, result.used_multipole, False),
            used_polar=jnp.where(finite_mask, result.used_polar, False),
            used_source_plane=jnp.where(finite_mask, result.used_source_plane, False),
            used_expanded_cartesian=jnp.where(
                finite_mask, result.used_expanded_cartesian, False
            ),
        )

    # ``x.shape[0]`` is static at trace time because this helper is called by
    # the per-dataset jitted curve.  Padding only adds masked-away epochs to
    # the final chunk; it lets one fixed-shape native program serve every
    # dataset without Python-side loops or a shape-dependent HMC target.
    count = x.shape[0]
    chunk_size = _LCBININT_PIPELINE_CHUNK_SIZE
    if count <= chunk_size:
        return apply_explicit_mask(evaluate_chunk(x, y, separation))

    chunk_count = (count + chunk_size - 1) // chunk_size
    padded_count = chunk_count * chunk_size
    pad_width = padded_count - count
    x_padded = jnp.pad(x, (0, pad_width))
    y_padded = jnp.pad(y, (0, pad_width))
    if dynamic_separation:
        separation_padded = jnp.pad(separation, (0, pad_width))
    else:
        separation_padded = separation

    def mapped(index):
        start = index * chunk_size
        chunk_x = jax.lax.dynamic_slice(x_padded, (start,), (chunk_size,))
        chunk_y = jax.lax.dynamic_slice(y_padded, (start,), (chunk_size,))
        if dynamic_separation:
            chunk_separation = jax.lax.dynamic_slice(
                separation_padded, (start,), (chunk_size,)
            )
        else:
            chunk_separation = separation_padded
        result = evaluate_chunk(chunk_x, chunk_y, chunk_separation)
        return (
            result.magnification,
            result.method,
            result.estimated_error,
            result.support_valid,
            result.value_converged,
            result.used_multipole,
            result.used_polar,
            result.used_source_plane,
            result.used_expanded_cartesian,
            result.attempted_counts,
        )

    mapped_result = jax.lax.map(
        mapped, jnp.arange(chunk_count, dtype=jnp.int32)
    )

    def flatten(field):
        return field.reshape((padded_count,) + field.shape[2:])[:count]

    result = TrajectoryMagnificationResult(
        magnification=flatten(mapped_result[0]),
        method=flatten(mapped_result[1]),
        estimated_error=flatten(mapped_result[2]),
        support_valid=flatten(mapped_result[3]),
        value_converged=flatten(mapped_result[4]),
        used_multipole=flatten(mapped_result[5]),
        used_polar=flatten(mapped_result[6]),
        used_source_plane=flatten(mapped_result[7]),
        used_expanded_cartesian=flatten(mapped_result[8]),
        attempted_counts=jnp.sum(mapped_result[9], axis=0),
    )

    return apply_explicit_mask(result)


@lru_cache(maxsize=1)
def _single_lens_identity(native, package):
    # Hash the loaded extension once, independent of dataset and plotting grid.
    commit, digest, build = _runtime_provenance(native, source_module=package)
    return {"engine_id": "lcbinint", "integrator_id": "lcbinint-single-f64",
            "engine_commit": commit, "native_sha256": digest, "native_build_id": build}


class _SingleLensCurve:
    """Compose prepared observer/source trajectories with one batched PSPL/FSPL solve."""

    name = "lcbinint"

    def __init__(self, geometry, profile, numerics):
        import jax
        import jax.numpy as jnp

        if profile.d or not 0 <= profile.c <= 1:
            raise ValueError("single lens requires linear limb darkening with 0 <= c <= 1")
        if (numerics._engine_options() or numerics.grad_tol is not None
                or numerics.execution == "legacy" or numerics.evaluation_plan is not None
                or numerics.strict or numerics.warn_on_uncertified or numerics.warn_on_preparation_drift):
            raise ValueError("single lens uses fixed precision without binary routing or tolerance controls")
        module = _import_backend("lcbinint")
        if not hasattr(module, "single_lens_magnification"):
            raise ImportError("rebuild lcbinint with single-lens support to use lens='single'")
        self.geometry = geometry
        self.profile = profile
        self.numerics = numerics
        self._identity = _single_lens_identity(module._lcbinint, module)
        pair = geometry.model.source == "binary"
        ratio_index = geometry.names.index("flux_ratio") if pair else None

        def solve(times, *theta):
            x, y, rho = geometry.evaluate(times, *theta)
            # At perfect alignment a finite disk has a zero spatial derivative.
            r2 = x*x+y*y
            u = jnp.where(r2 == 0., 0., jnp.sqrt(jnp.where(r2 == 0., 1., r2)))
            mag = module.single_lens_magnification(u, rho, profile.c, jax=True)
            if pair:
                ratio = theta[ratio_index]
                return (mag[0] + ratio*mag[1])/(1+ratio)
            return mag

        self._solve = jax.jit(solve)

    def magnification(self, times, values):
        import jax.numpy as jnp

        t = jnp.atleast_1d(jnp.asarray(times, dtype=jnp.float64))
        if t.ndim != 1:
            raise ValueError("single-lens times must be one-dimensional")
        return self._solve(t, *self.geometry.pack(values))

    def evaluate_with_diagnostics(self, times, values):
        mag = self.magnification(times, values)
        return mag, dict(self.configuration(), finite=np.isfinite(np.asarray(mag)))

    def configuration(self):
        return {"engine": self.name, "execution": "batch", "lens": "single",
                "plan": dict(self._identity),
                "source": self.geometry.model.source, "finite_source": self.numerics.finite_source,
                "limb_darkening_c": self.profile.c, "geometry": self.geometry.metadata()}


class _BatchCurve:
    """One resolved dataset adapter and reusable compiled value/JVP target."""

    def __init__(
        self,
        engine,
        plan,
        geometry=None,
        *,
        preparation_policy="batch",
        preparation_options=None,
    ):
        import jax
        import jax.numpy as jnp
        from ._geometry import PreparedGeometry
        from .physics import MicrolensModel
        from ._preparation import no_op_report

        self.name, self._plan = engine, plan
        self.geometry = geometry or PreparedGeometry(MicrolensModel())
        self._preparation_policy = preparation_policy
        self._preparation_options = preparation_options
        self._prepared_plan = None
        self._preparation_report = no_op_report(
            engine,
            preparation_policy,
            status="not_requested" if preparation_policy != "prepared" else "pending",
        )
        self._preparation_calls = 0
        self._prepared_geometry = None
        self._prepared_separation_is_dynamic = False
        self._traced_finite_route_cache = {}
        mask_spec = plan.finite_mask
        self._dynamic_separation = bool(
            getattr(getattr(self.geometry, "model", None), "orbital_motion", "static")
            != "static"
        )
        finite_source_requested = (
            mask_spec == "all_true"
            if isinstance(mask_spec, str)
            else bool(np.any(np.asarray(mask_spec, dtype=bool)))
        )
        self._uniform_lcbinint_pipeline = bool(
            self.name == "lcbinint"
            and plan.fixed_limb_darkening == (0.0, 0.0)
            and finite_source_requested
            and plan.integrator_id != "lcbinint-algebraic-batch-v3"
            # The existing prepared trajectory route already owns dynamic
            # separation, and its route decisions are part of the higher-order
            # geometry contract.  Keep the ordinary finite-source rescue on
            # static binaries (including annual/terrestrial parallax), where
            # the algebraic ABI used to return NaN.
            and not self._dynamic_separation
        )
        # The ordinary trajectory dispatcher is also the production route for
        # limb-darkened batch curves.  It performs the point/hexadecapole/
        # inverse-ray decision per epoch.  Explicit prepared curves retain
        # the fixed route plan below; ordinary batch curves must not pay that
        # calibration cost or reject a valid trajectory because one fixed
        # plan failed to reproduce a difficult epoch.
        self._limb_lcbinint_pipeline = bool(
            self.name == "lcbinint"
            and any(float(value) != 0.0 for value in plan.fixed_limb_darkening)
            and finite_source_requested
            and plan.integrator_id != "lcbinint-algebraic-batch-v3"
            and self._preparation_policy != "prepared"
        )
        self._ordinary_lcbinint_pipeline = bool(
            self._uniform_lcbinint_pipeline or self._limb_lcbinint_pipeline
        )
        # Only explicit prepared execution requires a fixed route calibration
        # for limb darkening.  The batch/auto route uses the native per-epoch
        # dispatcher directly, so it cannot accidentally become all-finite.
        self._requires_finite_route_plan = bool(
            self.name == "lcbinint"
            and plan.integrator_id != "lcbinint-algebraic-batch-v3"
            and any(float(value) != 0.0 for value in plan.fixed_limb_darkening)
            and self._preparation_policy == "prepared"
        )
        self._vbm_limb_darkening = bool(
            self.name == "vbm"
            and any(float(value) != 0.0 for value in plan.fixed_limb_darkening)
        )
        # The default public finite-source request means "use the backend's
        # safe finite/point route", not "force a contour integral at every
        # epoch".  An explicit tuple mask remains caller-owned.
        # The shared point/hexadecapole dispatcher reselects at every primal
        # evaluation.  Its custom JVP holds that decision only for the matching
        # local derivative; no preparation-time frozen mask is used for HMC.

        def make_value_geometry(active_plan):
            active_mask_spec = active_plan.finite_mask

            def mask_for(x):
                if active_mask_spec == "adaptive":
                    return None
                return jnp.asarray(
                    active_mask_spec
                    if not isinstance(active_mask_spec, str)
                    else jnp.full(
                        x.shape,
                        active_mask_spec == "all_true",
                        dtype=bool,
                    )
                )

            def native(g, jacobian):
                return NativeM1Batch._run_geometry(
                    engine,
                    g,
                    mask_for(g[0]),
                    active_plan,
                    jacobian=jacobian,
                )

            if self._ordinary_lcbinint_pipeline:
                def value_geometry(x, y, rho, q, s):
                    result = _ordinary_lcbinint_pipeline_result(
                        (x, y, rho, q, s),
                        active_plan,
                        preparation_options,
                        dynamic_separation=self._dynamic_separation,
                        limb_darkening=active_plan.fixed_limb_darkening,
                    )
                    return result.magnification
            else:
                @jax.custom_jvp
                def value_geometry(x, y, rho, q, s):
                    return native((x, y, rho, q, s), False).A

                @value_geometry.defjvp
                def geometry_jvp(primals, tangents):
                    result = native(primals, True)
                    tangent = sum(result.J_geom[:, i] * tangents[i] for i in range(5))
                    return result.A, tangent

            return value_geometry

        value_geometry = make_value_geometry(plan)
        self._make_value_geometry = make_value_geometry

        self._value_geometry = value_geometry

        def install(value_function):
            def evaluate(times, *theta):
                return value_function(*self.geometry.evaluate(times, *theta))

            self._evaluate = jax.jit(evaluate)

        self._install = install
        install(value_geometry)

        def diagnostic(times, *theta):
            active_mask_spec = plan.finite_mask
            if active_mask_spec == "adaptive":
                active_mask = None
            else:
                active_mask = jnp.asarray(
                    active_mask_spec
                    if not isinstance(active_mask_spec, str)
                    else jnp.full(
                        times.shape,
                        active_mask_spec == "all_true",
                        dtype=bool,
                    )
                )
            result = NativeM1Batch._run_geometry(
                engine,
                self.geometry.evaluate(times, *theta),
                active_mask,
                plan,
                jacobian=False,
            )
            return (result.A, result.status, result.method, result.value_error,
                    result.gradient_error, result.fallback_used)
        self._diagnostic = jax.jit(diagnostic)

    def magnification(self, times, values):
        import jax.numpy as jnp
        _require_cpu_x64()
        _eager_validate_physical(values)
        if not _is_tracer(times):
            self._plan.validate_inputs(times)
        if self._requires_finite_route_plan and self._prepared_plan is None:
            if _is_tracer(times) or any(_is_tracer(value) for value in values.values()):
                # A direct ``jax.grad`` call may arrive before a concrete
                # compile boundary, so its physical parameters cannot be used
                # to discover a native route.  Use one fixed Cartesian plan
                # for this exceptional direct-call path; model/HMC targets
                # always prepare the faster point/hexadecapole grouping first.
                return self._traced_finite_route(times, values)
            # Preserve the public direct-call signature while making the first
            # concrete call the compile/preparation boundary.  When ``times``
            # is itself traced, use the immutable dataset time array captured
            # by PreparedGeometry; route discovery cannot run inside a trace.
            preparation_times = self.geometry.times if _is_tracer(times) else times
            self.prepare(values, times=preparation_times)
            if self._prepared_plan is None:
                reason = self._preparation_report.reason or "finite-source route unavailable"
                raise RuntimeError(
                    "linear limb-darkened lcbinint requires a finite-source "
                    f"route plan; preparation failed: {reason}"
                )
        if not _is_tracer(times):
            self._maybe_warn_preparation_drift(times, values)
        return self._evaluate(jnp.asarray(times, dtype=jnp.float64), *self.geometry.pack(values))

    def _traced_finite_route(self, times, values):
        """Evaluate a fixed finite-source fallback when no concrete plan exists.

        This path is only for a direct differentiable call made before an
        explicit preparation point is available.  Its route tuple is built
        from shape and the immutable finite mask, never from traced source
        positions, so route discovery remains outside the JAX evaluation.
        """

        import jax.numpy as jnp
        from lcbinint_jax import planned
        from ._preparation import _candidate_resolution, _make_planned_function

        theta = self.geometry.pack(values)
        geometry = self.geometry.evaluate(
            jnp.asarray(times, dtype=jnp.float64), *theta
        )
        x, y, rho, q, separation = geometry
        count = int(x.shape[0])
        mask = self._plan.finite_mask
        if isinstance(mask, str):
            finite_mask = np.full(count, mask == "all_true", dtype=bool)
        else:
            finite_mask = np.asarray(mask, dtype=bool)
        methods = np.where(
            finite_mask, planned.CARTESIAN, planned.POINT_SOURCE
        )
        resolution = _candidate_resolution(self._preparation_options, self._plan)
        resolutions = np.where(
            methods == planned.CARTESIAN, resolution, 0
        )
        key = (count, tuple(int(value) for value in methods), resolution)
        function = self._traced_finite_route_cache.get(key)
        if function is None:
            c, d = self._plan.fixed_limb_darkening
            function = _make_planned_function(
                planned,
                tuple(int(value) for value in methods),
                tuple(int(value) for value in resolutions),
                moment_mode=(
                    "uniform" if c == 0.0 and d == 0.0
                    else "linear" if d == 0.0
                    else "two_coefficient"
                ),
                plan=self._plan,
            )
            self._traced_finite_route_cache[key] = function
        c, d = self._plan.fixed_limb_darkening
        model = getattr(self.geometry, "model", None)
        dynamic_separation = bool(
            model is not None and getattr(model, "orbital_motion", "static") != "static"
        )
        planned_separation = separation if dynamic_separation else separation[0]
        return function(
            x,
            y,
            planned_separation,
            q,
            rho,
            jnp.asarray(c, dtype=jnp.float64),
            jnp.asarray(d, dtype=jnp.float64),
        ).magnification

    def prepare(self, values, *, times=None, force=False):
        """Prepare an engine-owned route for the supplied initial geometry.

        This is an explicit operation.  Ordinary ``auto``/``batch`` curves do
        not pay calibration cost, while ``execution='prepared'`` curves are
        prepared by :class:`CompiledTarget` before its JAX target is built.
        """

        import jax
        import jax.numpy as jnp
        from ._preparation import (
            _as_geometry_arrays,
            _geometry_fingerprint,
            no_op_report,
            prepare_lcbinint_geometry,
        )

        if (
            self._preparation_policy != "prepared"
            and not self._requires_finite_route_plan
            and not force
        ):
            return self._preparation_report
        if times is None:
            times = self.geometry.times
        if times is None:
            self._preparation_report = no_op_report(
                self.name,
                self._preparation_policy,
                status="unsupported",
                reason="preparation needs the fixed dataset time array",
            )
            return self._preparation_report
        self._plan.validate_inputs(times)
        self._preparation_calls += 1
        theta = self.geometry.pack(values)
        geometry = self.geometry.evaluate(
            jnp.asarray(times, dtype=jnp.float64), *theta
        )
        try:
            arrays = _as_geometry_arrays(geometry)
        except Exception as error:
            self._preparation_report = no_op_report(
                self.name,
                self._preparation_policy,
                status="rejected",
                reason=str(error),
            )
            return self._preparation_report
        fingerprint = _geometry_fingerprint(
            arrays[0], arrays[1], arrays[4], arrays[3], arrays[2]
        )
        if (
            not force
            and self._prepared_plan is not None
            and (
                (
                    self._prepared_plan is not None
                    and self._prepared_plan.geometry_fingerprint == fingerprint
                )
            )
        ):
            from dataclasses import replace

            self._preparation_report = replace(
                self._preparation_report,
                reused=True,
                calls=self._preparation_calls,
            )
            return self._preparation_report

        if self._plan.integrator_id == "lcbinint-algebraic-batch-v3" and (
            self._dynamic_separation or self._plan.finite_mask != "all_false"
        ):
            # Static point-only models can reuse the fixed point plan below.
            # The experiment finite/dynamic dispatcher chooses routes per call.
            from ._preparation import PreparationReport

            started = time.perf_counter()
            self._evaluate(jnp.asarray(times, dtype=jnp.float64), *theta).block_until_ready()
            self._preparation_report = PreparationReport(
                self.name, self._preparation_policy, "jit_only", None,
                elapsed_seconds=time.perf_counter() - started, calls=self._preparation_calls,
                geometry_fingerprint=fingerprint,
                reason="experiment ABI routes finite or moving-lens epochs per native call",
            )
            self._prepared_geometry = arrays
            return self._preparation_report

        if self.name == "vbm":
            started = time.perf_counter()
            # VBM uniform-source or explicitly masked curves have no separate
            # route calibration here.  A requested preparation only primes
            # the exact curve executable; adaptive LD remains per-primal.
            self._evaluate(
                jnp.asarray(times, dtype=jnp.float64), *theta
            ).block_until_ready()
            from ._preparation import PreparationReport

            self._preparation_report = PreparationReport(
                self.name,
                self._preparation_policy,
                "jit_only",
                None,
                elapsed_seconds=0.0,
                calls=self._preparation_calls,
                geometry_fingerprint=fingerprint,
                reason=(
                    "VBM adaptive BinaryMag2 route is selected at each primal "
                    "state and held fixed only for its matching JVP"
                    if self._plan.finite_mask == "adaptive"
                    else "VBM has no geometry-independent route calibration ABI"
                ),
            )
            self._prepared_geometry = arrays
            return self._preparation_report

        if self.name != "lcbinint":
            self._preparation_report = no_op_report(
                self.name,
                self._preparation_policy,
                status="not_applicable",
            )
            return self._preparation_report

        if self._uniform_lcbinint_pipeline:
            # Uniform-source high-level curves use the ordinary routed
            # finite-source pipeline directly.  It contains the fixed JAX/FFI
            # point/multipole/inverse-ray ladder and does not need the
            # algebraic critical-event certificate as a value gate.
            self._evaluate(
                jnp.asarray(times, dtype=jnp.float64), *theta
            ).block_until_ready()
            from ._preparation import PreparationReport

            self._preparation_report = PreparationReport(
                self.name,
                self._preparation_policy,
                "jit_only",
                None,
                elapsed_seconds=0.0,
                calls=self._preparation_calls,
                geometry_fingerprint=fingerprint,
                reason="uniform source uses the ordinary finite-source pipeline",
            )
            self._prepared_geometry = arrays
            return self._preparation_report

        prepared, report = prepare_lcbinint_geometry(
            geometry=arrays,
            plan=self._plan,
            options=self._preparation_options,
            baseline=lambda x, y, rho, q, s: self._value_geometry(
                x,
                y,
                rho,
                q,
                jnp.broadcast_to(s, x.shape),
            ),
            policy=self._preparation_policy,
        )
        from dataclasses import replace

        self._preparation_report = replace(
            report, calls=self._preparation_calls
        )
        if prepared is None:
            self._prepared_plan = None
            self._prepared_geometry = None
            return self._preparation_report

        plan = prepared
        c, d = self._plan.fixed_limb_darkening
        # A static binary retains the scalar grouped FFI fast path.  An orbit
        # must pass the full per-epoch separation array to the trajectory
        # dispatcher installed by preparation.
        prepared_separation_is_dynamic = not np.allclose(
            np.asarray(arrays[4]),
            np.asarray(arrays[4])[0],
            rtol=0.0,
            atol=2.0e-13,
        )
        self._prepared_separation_is_dynamic = prepared_separation_is_dynamic

        def planned_separation(s):
            return s if prepared_separation_is_dynamic else s[0]

        fallback_function = plan.fallback_function

        def fixed_fallback(x, y, rho, q, s):
            if fallback_function is None:
                # Existing uniform-source plans retain their algebraic fallback
                # for backwards compatibility.  Limb-darkened plans always
                # carry a finite-source fallback and never reach this branch.
                return self._value_geometry(x, y, rho, q, s)
            return fallback_function(
                x,
                y,
                planned_separation(s),
                q,
                rho,
                jnp.asarray(c, dtype=jnp.float64),
                jnp.asarray(d, dtype=jnp.float64),
            )

        @jax.custom_jvp
        def prepared_geometry(x, y, rho, q, s):
            planned = plan.function(
                x,
                y,
                planned_separation(s),
                q,
                rho,
                jnp.asarray(c, dtype=jnp.float64),
                jnp.asarray(d, dtype=jnp.float64),
            )
            # A prepared plan is a fixed, calibrated route.  When its native
            # support certificate is valid for the whole batch, do not also
            # evaluate the algebraic fallback: ``jnp.where`` would eagerly
            # pay for both branches and erase the point of preparation.  If
            # drift invalidates even one row, conservatively fall back for the
            # complete batch so the public target never returns an uncertified
            # planned value or NaN.
            primary_valid = jnp.all(
                planned.support_valid & jnp.isfinite(planned.magnification)
            )
            return jax.lax.cond(
                primary_valid,
                lambda _: planned.magnification,
                lambda _: fixed_fallback(x, y, rho, q, s).magnification
                if fallback_function is not None
                else self._value_geometry(x, y, rho, q, s),
                operand=None,
            )

        @prepared_geometry.defjvp
        def prepared_geometry_jvp(primals, tangents):
            def planned_result(x, y, rho, q, s):
                return plan.function(
                    x,
                    y,
                    planned_separation(s),
                    q,
                    rho,
                    jnp.asarray(c, dtype=jnp.float64),
                    jnp.asarray(d, dtype=jnp.float64),
                )

            def fallback_result(x, y, rho, q, s):
                if fallback_function is None:
                    return self._value_geometry(x, y, rho, q, s)
                return fixed_fallback(x, y, rho, q, s)

            # The planned forward and geometry Jacobian are produced by one
            # grouped native call.  Limb-darkened curves use the precompiled
            # finite-source fallback only when the primary support certificate
            # has drifted out of validity; uniform curves retain their legacy
            # algebraic fallback.
            planned_primal, planned_tangent = jax.jvp(
                planned_result, primals, tangents
            )
            use_planned = jnp.all(
                planned_primal.support_valid & jnp.isfinite(planned_primal.magnification)
            )

            def planned_branch(_):
                return planned_primal.magnification, planned_tangent.magnification

            def fallback_branch(_):
                if fallback_function is None:
                    return jax.jvp(self._value_geometry, primals, tangents)
                fallback_primal, fallback_tangent = jax.jvp(
                    fallback_result, primals, tangents
                )
                return fallback_primal.magnification, fallback_tangent.magnification

            return jax.lax.cond(
                use_planned,
                planned_branch,
                fallback_branch,
                operand=None,
            )

        self._prepared_plan = plan
        self._prepared_geometry = arrays
        self._install(prepared_geometry)
        return self._preparation_report

    @property
    def preparation_report(self):
        return self._preparation_report

    def preparation_drift(self, values, *, times=None):
        """Return a lightweight concrete drift report for an installed plan."""

        if self._prepared_plan is None:
            return {"available": False, "changed": False, "reason": "no prepared plan"}
        if times is None:
            times = self.geometry.times
        if times is None:
            return {"available": False, "changed": False, "reason": "times unavailable"}
        import jax.numpy as jnp
        from ._preparation import _as_geometry_arrays, _geometry_fingerprint

        geometry = self.geometry.evaluate(
            jnp.asarray(times, dtype=jnp.float64), *self.geometry.pack(values)
        )
        arrays = _as_geometry_arrays(geometry)
        fingerprint = _geometry_fingerprint(
            arrays[0], arrays[1], arrays[4], arrays[3], arrays[2]
        )
        return {
            "available": True,
            "changed": fingerprint != self._prepared_plan.geometry_fingerprint,
            "geometry_fingerprint": fingerprint,
            "plan_id": self._preparation_report.plan_id,
        }

    def _maybe_warn_preparation_drift(self, times, values):
        import warnings

        if not (
            self._prepared_plan is not None
            and self._preparation_options is not None
            and getattr(self._preparation_options, "warn_on_preparation_drift", False)
        ):
            return
        if any(_is_tracer(value) for value in values.values()):
            return
        report = self.preparation_drift(values, times=times)
        if report.get("changed"):
            warnings.warn(
                "prepared engine route is being evaluated at geometry different "
                "from its calibration snapshot; call curve.prepare() at a new "
                "compile boundary to recalibrate",
                RuntimeWarning,
                stacklevel=3,
            )

    def configuration(self):
        # No magnification solve and no disk/provenance scan here.
        execution = (
            "prepared" if self._preparation_policy == "prepared" else "batch"
        )
        abi_version = (
            self._plan.integrator_id if self._plan.integrator_id == "lcbinint-algebraic-batch-v3" else
            "m1-linear-limb-f64-v3"
            if self._vbm_limb_darkening
            else "m1-public-f64-v1"
            if self.name == "vbm" and not _vbm_native_contract_available()
            else "m1-native-f64-v1"
        )
        return {"engine": self.name, "execution": execution,
                "plan": self._plan.identity(),
                "plan_hash": self._plan.plan_hash(), "strict": self._plan.strict,
                "warn_on_uncertified": self._plan.warn_on_uncertified,
                "abi_version": abi_version,
                "value_route": (
                    "vbm-linear-limb-darkening-routed"
                    if self._vbm_limb_darkening
                    else "ordinary-routed-pipeline"
                    if self._ordinary_lcbinint_pipeline
                    else "algebraic-boundary"
                ),
                "preparation": self._preparation_report.as_dict(),
                "geometry": self.geometry.metadata()}

    def evaluate_with_diagnostics(self, times, values):
        import jax.numpy as jnp
        _require_cpu_x64()
        _eager_validate_physical(values)
        self._plan.validate_inputs(times)
        if self._ordinary_lcbinint_pipeline:
            geometry = self.geometry.evaluate(
                jnp.asarray(times, dtype=jnp.float64),
                *self.geometry.pack(values),
            )
            result = _ordinary_lcbinint_pipeline_result(
                geometry,
                self._plan,
                self._preparation_options,
                dynamic_separation=self._dynamic_separation,
                limb_darkening=self._plan.fixed_limb_darkening,
            )
            available = jnp.isfinite(result.magnification)
            converged = (
                available
                & result.support_valid
                & result.value_converged
            )
            # The ordinary routed pipeline has a value/convergence estimate but
            # no independent geometry-gradient certificate.  Preserve the
            # finite value for likelihood evaluation while reporting that
            # distinction explicitly to diagnostics consumers.
            status = jnp.where(
                available,
                jnp.where(converged, _STATUS_CODES["GRAD_UNCERTIFIED"], _STATUS_CODES["VALUE_UNCERTIFIED"]),
                _STATUS_CODES["VALUE_UNCERTIFIED"],
            )
            method = jnp.where(
                result.method == 4,
                jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(2, dtype=jnp.int32),
            ).astype(jnp.int32)
            if self._plan.strict:
                # Keep strict mode honest: the ordinary route has no
                # standalone gradient certificate, so its diagnostic value is
                # not promoted to an OK result.
                reported = jnp.where(status == 0, result.magnification, jnp.nan)
            else:
                reported = result.magnification
            return reported, {
                "engine": self.name,
                "status": status,
                "method": method,
                # Keep the native route visible for audit/debugging without
                # changing the public point-vs-finite method code above.
                "route_method": result.method,
                "route_method_codes": {
                    "hexadecapole": 0,
                    "inverse_ray_cartesian": 1,
                    "inverse_ray_polar": 2,
                    "source_plane": 3,
                    "point_source": 4,
                },
                "value_error": result.estimated_error,
                "gradient_error": jnp.full_like(result.magnification, jnp.nan),
                "fallback_used": jnp.ones_like(status, dtype=jnp.bool_),
                "preparation": self._preparation_report.as_dict(),
                "metadata": self.configuration(),
            }
        if self._requires_finite_route_plan:
            if self._prepared_plan is None:
                self.prepare(values, times=times)
            if self._prepared_plan is None:
                reason = self._preparation_report.reason or "finite-source route unavailable"
                raise RuntimeError(
                    "linear limb-darkened lcbinint requires a finite-source "
                    f"route plan; preparation failed: {reason}"
                )
            if self._prepared_plan is not None:
                geometry = self.geometry.evaluate(
                    jnp.asarray(times, dtype=jnp.float64),
                    *self.geometry.pack(values),
                )
                x, y, rho, q, separation = geometry
                prepared_separation = (
                    separation
                    if self._prepared_separation_is_dynamic
                    else separation[0]
                )
                c, d = self._plan.fixed_limb_darkening
                planned = self._prepared_plan.function(
                    x,
                    y,
                    prepared_separation,
                    q,
                    rho,
                    jnp.asarray(c, dtype=jnp.float64),
                    jnp.asarray(d, dtype=jnp.float64),
                )
                primary_valid = planned.support_valid & jnp.isfinite(planned.magnification)
                if self._prepared_plan.fallback_function is not None:
                    fallback = self._prepared_plan.fallback_function(
                        x,
                        y,
                        prepared_separation,
                        q,
                        rho,
                        jnp.asarray(c, dtype=jnp.float64),
                        jnp.asarray(d, dtype=jnp.float64),
                    )
                    A = jnp.where(primary_valid, planned.magnification, fallback.magnification)
                    method = jnp.where(
                        primary_valid,
                        jnp.asarray(self._prepared_plan.methods, dtype=jnp.int32),
                        jnp.asarray(self._prepared_plan.fallback_methods, dtype=jnp.int32),
                    )
                    fallback_used = ~primary_valid
                else:
                    A = planned.magnification
                    method = jnp.asarray(self._prepared_plan.methods, dtype=jnp.int32)
                    fallback_used = jnp.zeros_like(primary_valid)
                finite = jnp.isfinite(A)
                status = jnp.where(finite, _STATUS_CODES["OK"], _STATUS_CODES["VALUE_UNCERTIFIED"])
                ve = jnp.where(finite, 0.0, jnp.inf)
                ge = jnp.where(finite, 0.0, jnp.inf)
                return A, {
                    "engine": self.name,
                    "status": status,
                    "method": method,
                    "value_error": ve,
                    "gradient_error": ge,
                    "fallback_used": fallback_used,
                    "preparation": self._preparation_report.as_dict(),
                    "metadata": self.configuration(),
                }
        if self._vbm_limb_darkening:
            geometry = self.geometry.evaluate(
                jnp.asarray(times, dtype=jnp.float64),
                *self.geometry.pack(values),
            )
            checked = self._plan.validate_inputs(times)
            result = NativeM1Batch._run_geometry(
                "vbm",
                geometry,
                None
                if checked.finite_mask is None
                else jnp.asarray(checked.finite_mask, dtype=bool),
                self._plan,
                jacobian=True,
            )
            return result.A, {
                "engine": self.name,
                "status": result.status,
                "method": result.method,
                "route_method": result.method,
                "route_method_codes": {
                    "point_source": 0,
                    "hexadecapole": 1,
                    "finite_contour": 2,
                },
                "value_error": result.value_error,
                "gradient_error": result.gradient_error,
                "fallback_used": result.fallback_used,
                "preparation": self._preparation_report.as_dict(),
                "metadata": self.configuration(),
            }
        A, status, method, ve, ge, fallback = self._diagnostic(
            jnp.asarray(times, dtype=jnp.float64), *self.geometry.pack(values))
        return A, {"engine": self.name, "status": status, "method": method,
                   "value_error": ve, "gradient_error": ge, "fallback_used": fallback,
                   "preparation": self._preparation_report.as_dict(),
                   "metadata": self.configuration()}


def _import_backend(module_name):
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise

    # Developer checkouts commonly keep the three repositories as siblings.
    # Installed packages always win; this fallback only makes that checkout
    # layout usable without mutating the user's environment.
    repository = Path(__file__).resolve().parents[2]
    checkout = repository.parent / module_name.replace("_", "-")
    for source in (checkout / "src", checkout / "python"):
        if source.is_dir():
            sys.path.insert(0, str(source))
            try:
                return importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if error.name != module_name:
                    raise
            finally:
                try:
                    sys.path.remove(str(source))
                except ValueError:
                    pass
    raise ModuleNotFoundError(
        f"{module_name} is required by this magnification engine; install it "
        "or choose another engine"
    )


def _require_static_binary_single(microlensing, engine):
    unsupported = []
    if microlensing.lens != "binary":
        unsupported.append(f"lens={microlensing.lens!r}")
    if microlensing.source != "single":
        unsupported.append(f"source={microlensing.source!r}")
    if microlensing.parallax:
        unsupported.append("parallax=True")
    if microlensing.orbital_motion != "static":
        unsupported.append(f"orbital_motion={microlensing.orbital_motion!r}")
    if microlensing.xallarap != "none":
        unsupported.append(f"xallarap={microlensing.xallarap!r}")
    if unsupported:
        raise NotImplementedError(
            f"the {engine} adapter currently supports static binary-lens, "
            "single-source curves; unsupported: " + ", ".join(unsupported)
        )


def _requires_geometry_batch(microlensing):
    """Whether the model has parameters owned by :class:`PreparedGeometry`."""

    return bool(
        microlensing.parallax
        or microlensing.orbital_motion != "static"
        or microlensing.xallarap != "none"
    )


class _VbmCurve:
    name = "vbm"

    def __init__(self, microlensing, numerics, limb_darkening):
        _require_static_binary_single(microlensing, self.name)
        module = _import_backend("autodiff_vbm")
        if limb_darkening.d != 0.0:
            raise ValueError(
                "autodiff-vbm currently supports only linear limb darkening "
                "with d=0"
            )
        if limb_darkening.c != 0.0:
            _vbm_limb_darkening_api()
            if numerics.finite_source == "point":
                raise ValueError(
                    "autodiff-vbm linear limb darkening requires finite_source='finite' "
                    "or 'adaptive'"
                )
        self._curve = module.AutodiffVBM()
        if numerics.tol is not None:
            self._curve.Tol = float(numerics.tol)
        if numerics.reltol is not None:
            self._curve.RelTol = float(numerics.reltol)
        self._finite_source = numerics.finite_source
        self._limb_darkening = limb_darkening
        self._plan = (_resolve_plan("vbm", numerics.evaluation_plan)
                      if numerics.evaluation_plan is not None else None)

    def magnification(self, times, values):
        # This compatibility adapter is used only by explicit legacy callers.
        # The normal batch/HMC path carries the EvaluationPlan through the
        # native ABI, including adaptive VBM routing.
        if self._plan is not None:
            return compile_m1_curve("vbm", values, times, self._plan).value()
        import jax.numpy as jnp
        parameters = jnp.asarray((jnp.log(values["s"]), jnp.log(values["q"]), values["u0"],
                                  values["alpha"], jnp.log(values["rho"]), jnp.log(values["tE"]), values["t0"]), dtype=jnp.float64)
        if self._finite_source == "finite":
            self._curve.finite_mask = jnp.ones(jnp.shape(times), dtype=bool)
        elif self._finite_source == "point":
            self._curve.finite_mask = jnp.zeros(jnp.shape(times), dtype=bool)
        else:
            self._curve.finite_mask = None
        if self._limb_darkening.c != 0.0:
            return self._curve.BinaryLightCurve(
                parameters,
                jnp.asarray(times, dtype=jnp.float64),
                a1=self._limb_darkening.c,
            )[0]
        return self._curve.BinaryLightCurve(
            parameters, jnp.asarray(times, dtype=jnp.float64)
        )[0]


class _LcbinintCurve:
    name = "lcbinint"

    def __init__(self, microlensing, numerics, limb_darkening):
        _require_static_binary_single(microlensing, self.name)
        module = _import_backend("lcbinint")
        options = numerics._engine_options()
        options.pop("finite_source", None)
        options.pop("grad_tol", None)
        selected = module.Options(jax=True, coordinates="vbm", **options)
        profile = module.LimbDarkening(limb_darkening.c, limb_darkening.d)
        self._curve = module.LightCurve(
            lens="binary",
            source="single",
            limb_darkening=profile,
            options=selected,
        )
        self._numerics = numerics
        self._limb_darkening = limb_darkening
        self._plan = (_resolve_plan("lcbinint", numerics.evaluation_plan)
                      if numerics.evaluation_plan is not None else None)

    def magnification(self, times, values):
        # The public lcbinint callable deliberately rejects unknown keys.  A
        # model value mapping also contains fluxes and unrelated priors, so
        # pass only physical magnification parameters through the adapter.
        if self._plan is not None:
            if self._plan.fixed_limb_darkening != (self._limb_darkening.c, self._limb_darkening.d):
                raise ValueError("EvaluationPlan fixed_limb_darkening must match dataset limb darkening")
            return compile_m1_curve("lcbinint", values, times, self._plan).value()
        names = ("t0", "tE", "u0", "alpha", "s", "q", "rho")
        return self._curve(times, {name: values[name] for name in names})


def magnification(
    times,
    values,
    *,
    engine="auto",
    limb_darkening=None,
    microlensing=None,
    numerics=None,
):
    """Evaluate a differentiable magnification curve in physical parameters."""

    selected = engine if isinstance(engine, Engine) else Engine(engine)
    return selected.magnification(
        times,
        values,
        limb_darkening=limb_darkening,
        microlensing=microlensing,
        numerics=numerics,
    )


__all__ = ["Engine", "magnification", "EvaluationPlan", "NativeM1Batch", "compile_m1_curve"]
