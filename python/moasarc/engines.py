"""Backend-neutral differentiable magnification engines."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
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
    finite_mask: np.ndarray
    parameter_order: tuple = _PHYSICAL_ORDER
    geometry_order: tuple = _GEOMETRY_ORDER


@dataclass(frozen=True)
class EvaluationPlan:
    """Immutable numerical target for one static-binary M1 curve.

    This is deliberately separate from :class:`Numerics`: a plan freezes the
    mask and every tolerance/policy that may affect a native result.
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
        if isinstance(self.finite_mask, str) and self.finite_mask not in {"all_true", "all_false"}:
            raise ValueError("finite_mask must be 'all_true', 'all_false', or a bool array")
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
        if isinstance(mask_value, str):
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
        return {"point_count": int(np.count_nonzero(np.asarray(self.method) == self.metadata["point_method_code"])),
                "finite_count": int(np.count_nonzero(np.asarray(self.method) == self.metadata["finite_method_code"])),
                "fallback_count": int(np.count_nonzero(np.asarray(self.fallback_used))),
                "value_failed_count": int(np.count_nonzero(status == _STATUS_CODES["VALUE_UNCERTIFIED"])),
                "value_uncertified_count": int(np.count_nonzero(status == _STATUS_CODES["VALUE_UNCERTIFIED"])),
                "structural_failure_count": int(np.count_nonzero(np.isin(status, [1,4,5,6]))),
                "gradient_uncertified_count": int(np.count_nonzero(status == _STATUS_CODES["GRAD_UNCERTIFIED"])),
                "invalid_count": int(np.count_nonzero(status == _STATUS_CODES["INVALID_INPUT"])),
                "worst_value_error": float(np.max(ve[np.isfinite(ve)])) if np.any(np.isfinite(ve)) else np.nan,
                "worst_gradient_error": float(np.max(ge[np.isfinite(ge)])) if np.any(np.isfinite(ge)) else np.nan}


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
    for parent in (source_path.parent, *source_path.parents):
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
        from autodiff_vbm import _autodiff_vbm_native
        commit, digest, build = _runtime_provenance(_autodiff_vbm_native)
        policy_aliases = {
            "engine-m1-explicit": "vbm-caustic-absolute-gradient-v2",
            "engine-m1-tight-reference-v1": "vbm-caustic-absolute-gradient-v2",
            "vbm-caustic-absolute-gradient-v2": "vbm-caustic-absolute-gradient-v2",
            "vbm-caustic-default-v1": "vbm-caustic-default-v1",
        }
        try:
            native_policy = policy_aliases[prototype.refinement_policy_id]
        except KeyError as error:
            raise ValueError(f"unsupported vbm refinement policy {prototype.refinement_policy_id!r}") from error
        integrator = "autodiff-vbm-contract-v1"
    elif engine == "lcbinint":
        import lcbinint
        import lcbinint._lcbinint as native_module
        commit, digest, build = _runtime_provenance(native_module, source_module=lcbinint)
        if prototype.refinement_policy_id not in {
            "engine-m1-explicit", "engine-m1-tight-reference-v1", "algebraic-critical-events-v2"
        }:
            raise ValueError(f"unsupported lcbinint refinement policy {prototype.refinement_policy_id!r}")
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
    else:
        raise ValueError("engine must be 'vbm' or 'lcbinint'")
    return replace(prototype, engine_id=engine, integrator_id=integrator,
                   engine_commit=commit, native_sha256=digest,
                   native_build_id=build, refinement_policy_id=native_policy,
                   native_refinement_policy_id=native_policy)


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
            mask = jnp.asarray(checked.finite_mask)
            times = jnp.asarray(checked.times, dtype=jnp.float64)
        else:
            times = jnp.asarray(times, dtype=jnp.float64)
            mask = jnp.asarray(plan.finite_mask if not isinstance(plan.finite_mask, str)
                               else np.full(times.shape, plan.finite_mask == "all_true", bool), dtype=bool)
        x, y, s, q, rho, *_ = _trajectory(physical, times)
        separation = jnp.broadcast_to(s, times.shape)
        return NativeM1Batch._run_geometry(engine, (x, y, rho, q, separation), mask, plan, jacobian=jacobian)

    @staticmethod
    def _run_geometry(engine, geometry, mask, plan, *, jacobian):
        """Internal geometry-only ABI; no orbital parameters cross this boundary."""
        import jax.numpy as jnp
        x, y, rho, q, separation = geometry
        times = x  # shape only
        if engine == "vbm":
            from autodiff_vbm import _kernel
            native = _kernel.native_value_jacobian_f64_v1 if jacobian else _kernel.native_forward_f64_v1
            output = native(x, y, rho, q, separation, tol=plan.value_atol,
                            retol=plan.value_rtol, grad_tol=plan.gradient_atol,
                            finite_mask=mask, strict=plan.strict,
                            refinement_policy_id=plan.native_refinement_policy_id)
            if jacobian:
                A, J, ve, ge, status, method, diag = output
            else:
                A, ve, status, method, diag = output; J = jnp.full((times.size, 5), jnp.nan); ge = jnp.full(times.shape, jnp.nan)
            refinement, fallback, roots, lens = (diag[:, i] for i in range(4))
            integrator, point_method, finite_method = plan.integrator_id, 0, 1
        elif engine == "lcbinint":
            from lcbinint_jax import cpp_backend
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
                    "source_commit": plan.engine_commit, "native_build_id": plan.native_build_id, "native_sha256": plan.native_sha256, "abi_version": "m1-native-f64-v1",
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
        return self.plan.identity() | {"plan_hash": self.plan.plan_hash(),
                                      "source_commit": self.plan.engine_commit,
                                      "abi_version": "m1-native-f64-v1",
                                      "physical_order": list(_PHYSICAL_ORDER),
                                      "geometry_order": list(_GEOMETRY_ORDER),
                                      "status_codes": dict(_STATUS_CODES),
                                      "point_method_code": 0 if self.engine == "vbm" else 1,
                                      "finite_method_code": 1 if self.engine == "vbm" else 2,
                                      "unavailable_integer_sentinel": _UNAVAILABLE,
                                      "warn_on_uncertified": self.plan.warn_on_uncertified}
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

    ``auto`` chooses ``vbm`` for a uniform source and ``lcbinint`` when a
    dataset has non-zero limb darkening.  The choice is made once when a
    likelihood is built and therefore cannot change inside an HMC trajectory.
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
        has_profile = limb_darkening.c != 0.0 or limb_darkening.d != 0.0
        selected = "lcbinint" if self.name == "auto" and has_profile else self.name
        selected = "vbm" if selected == "auto" else selected
        if selected == "vbm" and has_profile:
            raise ValueError(
                "the vbm engine supports only a uniform source; choose "
                "engine='lcbinint' or engine='auto' for limb darkening"
            )
        return selected

    def curve(self, *, limb_darkening=None, microlensing=None, numerics=None, _geometry=None):
        limb_darkening = limb_darkening or LimbDarkening.none()
        microlensing = microlensing or MicrolensModel()
        numerics = Numerics() if numerics is None else numerics
        if not isinstance(numerics, Numerics):
            raise TypeError("numerics must be a Numerics instance")
        selected = self.resolve(limb_darkening)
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
                "finite_source='finite' or 'point'"
            )
        _require_static_binary_single(microlensing, selected)
        if selected == "vbm" and (set(numerics._engine_options()) - {"tol", "reltol"}):
            raise ValueError("lcbinint-only controls cannot configure vbm; use dataset-specific numerics")
        if selected == "lcbinint" and (numerics.finite_source == "point" or numerics.grad_tol is not None):
            raise ValueError("lcbinint point/grad_tol controls require execution='batch'")
        if selected == "vbm":
            return _VbmCurve(microlensing, numerics)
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
    legacy = numerics.execution == "legacy" or (
        numerics.execution == "auto" and numerics.evaluation_plan is None
        and (legacy_options or numerics.finite_source == "adaptive"))
    if legacy:
        if numerics.evaluation_plan is not None:
            raise ValueError("evaluation_plan cannot be combined with execution='legacy'")
        if numerics.strict is not None or numerics.warn_on_uncertified is not None:
            raise ValueError("strict/warn_on_uncertified require execution='batch'")
        return None
    if legacy_options and not preparing:
        raise ValueError("legacy-only numerical options cannot configure batch execution: "
                         + ", ".join(sorted(legacy_options)))
    if numerics.finite_source == "adaptive":
        raise ValueError(
            "batch/prepared execution requires a fixed finite/point mask, not 'adaptive'"
        )
    overrides = {"value_atol": numerics.tol, "value_rtol": numerics.reltol,
                 "gradient_atol": numerics.grad_tol, "strict": numerics.strict,
                 "warn_on_uncertified": numerics.warn_on_uncertified}
    if numerics.evaluation_plan is not None:
        plan = EvaluationPlan.coerce(numerics.evaluation_plan)
        for name, value in overrides.items():
            if value is not None and value != getattr(plan, name):
                raise ValueError(f"Numerics conflicts with evaluation_plan.{name}; configure it once")
        if numerics.finite_source != "finite":
            raise ValueError("evaluation_plan owns finite_mask; do not also set finite_source")
        if plan.fixed_limb_darkening != (limb_darkening.c, limb_darkening.d):
            raise ValueError("EvaluationPlan fixed_limb_darkening must match dataset limb darkening")
        return plan
    return EvaluationPlan(**{key: value for key, value in overrides.items() if value is not None},
                          fixed_limb_darkening=(limb_darkening.c, limb_darkening.d),
                          finite_mask="all_false" if numerics.finite_source == "point" else "all_true")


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
        # A limb-darkened LCBININT curve must use the ordinary finite-source
        # dispatcher even under the public ``batch``/``auto`` policy.  The
        # algebraic critical-event ABI is only a local caustic route and is
        # not a valid whole-curve fallback for such data.
        self._requires_finite_route_plan = bool(
            self.name == "lcbinint"
            and any(float(value) != 0.0 for value in plan.fixed_limb_darkening)
        )

        def mask_for(x):
            return jnp.asarray(mask_spec if not isinstance(mask_spec, str)
                               else jnp.full(x.shape, mask_spec == "all_true", dtype=bool))

        def native(g, jacobian):
            return NativeM1Batch._run_geometry(engine, g, mask_for(g[0]), plan, jacobian=jacobian)

        @jax.custom_jvp
        def value_geometry(x, y, rho, q, s):
            return native((x, y, rho, q, s), False).A

        @value_geometry.defjvp
        def geometry_jvp(primals, tangents):
            result = native(primals, True)
            tangent = sum(result.J_geom[:, i] * tangents[i] for i in range(5))
            return result.A, tangent

        self._value_geometry = value_geometry

        def install(value_function):
            def evaluate(times, *theta):
                return value_function(*self.geometry.evaluate(times, *theta))

            self._evaluate = jax.jit(evaluate)

        self._install = install
        install(value_geometry)

        def diagnostic(times, *theta):
            result = native(self.geometry.evaluate(times, *theta), False)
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
            and self._prepared_plan.geometry_fingerprint == fingerprint
        ):
            from dataclasses import replace

            self._preparation_report = replace(
                self._preparation_report,
                reused=True,
                calls=self._preparation_calls,
            )
            return self._preparation_report

        if self.name == "vbm":
            # VBM has no separate route planner in the integration ABI.  A
            # requested preparation still primes the exact curve executable,
            # but it never pretends to own an LCBININT-style route plan.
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
                reason="VBM has no geometry-independent route calibration ABI",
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
        return {"engine": self.name, "execution": execution,
                "plan": self._plan.identity(),
                "plan_hash": self._plan.plan_hash(), "strict": self._plan.strict,
                "warn_on_uncertified": self._plan.warn_on_uncertified,
                "preparation": self._preparation_report.as_dict(),
                "geometry": self.geometry.metadata()}

    def evaluate_with_diagnostics(self, times, values):
        import jax.numpy as jnp
        _require_cpu_x64()
        _eager_validate_physical(values)
        self._plan.validate_inputs(times)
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

    def __init__(self, microlensing, numerics):
        _require_static_binary_single(microlensing, self.name)
        module = _import_backend("autodiff_vbm")
        self._curve = module.AutodiffVBM()
        if numerics.tol is not None:
            self._curve.Tol = float(numerics.tol)
        if numerics.reltol is not None:
            self._curve.RelTol = float(numerics.reltol)
        self._curve.grad_tol = numerics.grad_tol
        self._finite_source = numerics.finite_source
        self._plan = (_resolve_plan("vbm", numerics.evaluation_plan)
                      if numerics.evaluation_plan is not None else None)

    def magnification(self, times, values):
        # The normal M1/HMC path is the explicit one-call ABI.  ``adaptive``
        # remains the historical prediction-only path because its mask is not
        # an immutable HMC target.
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
        return self._curve.BinaryLightCurve(parameters, jnp.asarray(times, dtype=jnp.float64))[0]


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
