"""Model-bound inference procedures for optimization and initialization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
from typing import Any

import numpy as np

from .target import CompiledTarget, _call_named
from .variational import SVIConfig, SVIResult, _fit_gaussian


def _readonly(value, *, ndim=None):
    array = np.array(np.asarray(value, dtype=float), copy=True)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"expected an array with ndim={ndim}, got {array.ndim}")
    array.setflags(write=False)
    return array


def _numpy_values(values):
    result = {}
    for name, value in values.items():
        array = np.asarray(value)
        result[name] = float(array) if array.ndim == 0 else np.array(array, copy=True)
    return result


def _covariance_payload(value):
    """Return an explicit covariance from an array-like metric container."""

    if isinstance(value, Mapping):
        for key in ("covariance", "initial_covariance"):
            if key in value:
                return value[key]
        raise ValueError(
            "initial_covariance mappings must contain 'covariance' or "
            "'initial_covariance'"
        )
    covariance = getattr(value, "covariance", None)
    return covariance if covariance is not None else value


def _covariance_array(value):
    """Normalize a covariance input without assuming its target dimension."""

    try:
        array = np.asarray(_covariance_payload(value), dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(
            "initial_covariance must be a finite vector/matrix or expose "
            "a covariance attribute"
        ) from error
    if array.ndim not in (1, 2):
        raise ValueError("initial_covariance must be a vector or square matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError("initial_covariance must contain only finite values")
    if array.ndim == 2 and array.shape[0] != array.shape[1]:
        raise ValueError("initial_covariance must be square")
    return np.array(array, copy=True)


def _coerce_initial_covariance(value, dimension, config, coordinate_names=None):
    """Validate and regularize an initial inverse-Hessian approximation.

    The covariance uses the compiled target's sampler coordinates. A vector
    is interpreted as a diagonal covariance; a matrix must be symmetric.  A
    semidefinite Fisher estimate is accepted and lifted to the configured
    eigenvalue floor, while a genuinely indefinite matrix is rejected.
    """

    source_names = (
        value.get("coordinate_names")
        if isinstance(value, Mapping) and "coordinate_names" in value
        else getattr(value, "coordinate_names", None)
    )
    if source_names is not None and coordinate_names is not None:
        source_names = tuple(str(name) for name in source_names)
        target_names = tuple(str(name) for name in coordinate_names)
        if source_names != target_names:
            raise ValueError(
                "initial_covariance coordinate_names do not match the "
                "compiled target"
            )
    array = _covariance_array(value)
    if array.ndim == 1:
        if array.shape != (dimension,):
            raise ValueError(
                "initial_covariance diagonal has dimension "
                f"{array.size}, expected {dimension}"
            )
        array = np.diag(array)
    elif array.shape != (dimension, dimension):
        raise ValueError(
            "initial_covariance has shape "
            f"{array.shape}, expected {(dimension, dimension)}"
        )
    if not np.allclose(array, array.T, rtol=0.0, atol=1e-12):
        raise ValueError("dense initial_covariance must be symmetric")
    array = 0.5 * (array + array.T)
    eigenvalues, eigenvectors = np.linalg.eigh(array)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if np.min(eigenvalues) < -1e-12 * scale:
        raise ValueError("dense initial_covariance must be positive semidefinite")
    eigenvalues = np.clip(
        eigenvalues,
        config.eigenvalue_floor,
        config.eigenvalue_ceiling,
    )
    result = (eigenvectors * eigenvalues) @ eigenvectors.T
    return 0.5 * (result + result.T)


def _sampled_values(target, values):
    return {
        name: float(np.asarray(values[name]))
        for name in target.physical_names
        if name in values and np.asarray(values[name]).ndim == 0
    }


@dataclass(frozen=True)
class OptimizeConfig:
    """Configuration for posterior optimization in sampler coordinates."""

    method: str = "L-BFGS-B"
    maxiter: int = 1000
    history_size: int = 10
    gtol: float = 1e-6
    ftol: float = 1e-10
    maxls: int = 20
    x64: bool = True

    def __post_init__(self):
        method = str(self.method).upper().replace("_", "-")
        if method in {"LBFGS", "L-BFGS"}:
            method = "L-BFGS-B"
        if method != "L-BFGS-B":
            raise ValueError("the supported posterior optimizer is 'L-BFGS-B'")
        object.__setattr__(self, "method", method)
        for name in ("maxiter", "history_size", "maxls"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        for name in ("gtol", "ftol"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        if not isinstance(self.x64, (bool, np.bool_)):
            raise TypeError("x64 must be boolean")


@dataclass
class FisherLaplaceResult:
    """Local Gaussian in sampler coordinates and its decoded physical draws."""

    target: CompiledTarget = field(repr=False)
    mode: OptimizationResult
    covariance: np.ndarray
    sampler_positions: np.ndarray
    samples: dict[str, np.ndarray]
    diagnostics: dict


@dataclass
class OptimizationResult:
    """Posterior mode estimate and its sampler-coordinate provenance."""

    target: CompiledTarget = field(repr=False)
    sampler_position: np.ndarray
    values: dict[str, Any]
    init_param: dict[str, float]
    log_density: float
    gradient: np.ndarray
    success: bool
    status: int
    message: str
    iterations: int
    function_evaluations: int
    gradient_evaluations: int
    trajectory: np.ndarray
    scipy_result: Any = field(repr=False)

    def __post_init__(self):
        self.sampler_position = _readonly(self.sampler_position, ndim=1)
        self.gradient = _readonly(self.gradient, ndim=1)
        self.trajectory = _readonly(self.trajectory, ndim=2)

    @property
    def objective(self):
        return -self.log_density


@dataclass(frozen=True)
class LeastSquaresConfig:
    """Configuration for residual-only chi-square minimization."""

    method: str = "trf"
    max_nfev: int | None = None
    ftol: float = 1e-8
    xtol: float = 1e-8
    gtol: float = 1e-8
    x_scale: str | np.ndarray = "jac"
    x64: bool = True

    def __post_init__(self):
        method = str(self.method).lower()
        if method not in {"trf", "lm"}:
            raise ValueError("least-squares method must be 'trf' or 'lm'")
        object.__setattr__(self, "method", method)
        if self.max_nfev is not None:
            value = self.max_nfev
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError("max_nfev must be a positive integer")
            object.__setattr__(self, "max_nfev", int(value))
        for name in ("ftol", "xtol", "gtol"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        if isinstance(self.x_scale, str):
            if self.x_scale != "jac":
                raise ValueError("string x_scale must be 'jac'")
        else:
            scale = np.asarray(self.x_scale, dtype=float)
            if scale.ndim != 1 or np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
                raise ValueError("array x_scale must be a positive finite vector")
            scale = np.array(scale, copy=True)
            scale.setflags(write=False)
            object.__setattr__(self, "x_scale", scale)
        if not isinstance(self.x64, (bool, np.bool_)):
            raise TypeError("x64 must be boolean")


@dataclass
class LeastSquaresResult:
    """Residual-only solution in physical and sampler coordinates."""

    target: CompiledTarget = field(repr=False)
    sampler_position: np.ndarray
    values: dict[str, Any]
    init_param: dict[str, float]
    residuals: np.ndarray
    jacobian: np.ndarray
    cost: float
    optimality: float
    success: bool
    status: int
    message: str
    function_evaluations: int
    jacobian_evaluations: int | None
    included_terms: tuple[str, ...]
    ignored_terms: tuple[str, ...]
    scipy_result: Any = field(repr=False)

    def __post_init__(self):
        self.sampler_position = _readonly(self.sampler_position, ndim=1)
        self.residuals = _readonly(self.residuals, ndim=1)
        self.jacobian = _readonly(self.jacobian, ndim=2)

    @property
    def chi2(self):
        return float(np.dot(self.residuals, self.residuals))


class _Objective:
    def __init__(self, target):
        self.target = target
        self.nonfinite_evaluations = 0

    def evaluate(self, position):
        position = np.asarray(position, dtype=float)
        try:
            value, gradient = self.target.value_and_grad(position)
            value = float(np.asarray(value))
            gradient = np.asarray(gradient, dtype=float)
        except (FloatingPointError, OverflowError, ValueError):
            # Support transforms and eager engines are allowed to reject a
            # trial point (for example, exp(z_log_tE) underflowing to zero).
            # L-BFGS needs that point to be represented as an invalid trial,
            # not as an exception that aborts optimization.
            self.nonfinite_evaluations += 1
            value = math.nan
            gradient = np.full(position.shape, np.nan, dtype=float)
        if not math.isfinite(value) or not np.all(np.isfinite(gradient)):
            self.nonfinite_evaluations += 1
            objective = 1e100
            objective_gradient = np.zeros_like(position)
        else:
            objective = -value
            objective_gradient = -gradient
        return float(objective), objective_gradient


def _run_optimizer(
    target,
    start,
    config,
    *,
    initial_covariance=None,
    reference_position=None,
):
    from scipy.optimize import minimize
    from copy import copy as shallow_copy

    objective = _Objective(target)
    start = np.asarray(start, dtype=float)
    trajectory = [np.array(start, copy=True)]

    if initial_covariance is None:
        optimizer_start = start

        def to_target(position):
            return np.asarray(position, dtype=float)

        def optimizer_objective(position):
            return objective.evaluate(to_target(position))

    else:
        # SciPy's L-BFGS-B interface does not expose a dense initial inverse
        # Hessian.  Optimize in coordinates whitened by the supplied
        # covariance instead: if C ~= H^-1 and C = L L^T, x = x_ref + L z
        # makes the local Hessian in z approximately the identity.  The
        # trajectory is always recorded back in the target coordinates.
        covariance = np.asarray(initial_covariance, dtype=float)
        reference = (
            np.asarray(target.initial_position, dtype=float)
            if reference_position is None
            else np.asarray(reference_position, dtype=float)
        )
        chol = np.linalg.cholesky(covariance)
        optimizer_start = np.linalg.solve(chol, start - reference)

        def to_target(position):
            return reference + chol @ np.asarray(position, dtype=float)

        def optimizer_objective(position):
            value, gradient = objective.evaluate(to_target(position))
            return value, chol.T @ gradient

    def callback(position):
        trajectory.append(np.array(to_target(position), dtype=float, copy=True))

    result = minimize(
        optimizer_objective,
        optimizer_start,
        method=config.method,
        jac=True,
        callback=callback,
        options={
            "maxiter": config.maxiter,
            "maxcor": config.history_size,
            "gtol": config.gtol,
            "ftol": config.ftol,
            "maxls": config.maxls,
        },
    )
    final = np.asarray(to_target(result.x), dtype=float)
    if not np.array_equal(trajectory[-1], final):
        trajectory.append(np.array(final, copy=True))
    try:
        log_density, gradient = target.value_and_grad(final)
        log_density = float(np.asarray(log_density))
        gradient = np.asarray(gradient, dtype=float)
    except (FloatingPointError, OverflowError, ValueError):
        log_density = -math.inf
        gradient = np.full(final.shape, np.nan, dtype=float)
    decoded = _numpy_values(target.decode(final))
    success = bool(
        result.success
        and math.isfinite(log_density)
        and np.all(np.isfinite(gradient))
    )
    message = str(result.message)
    if objective.nonfinite_evaluations:
        message += f"; non-finite trial evaluations={objective.nonfinite_evaluations}"
    scipy_result = result
    if initial_covariance is not None:
        # Keep the public diagnostic result in sampler coordinates rather than
        # leaking the private whitened optimization coordinates.
        scipy_result = shallow_copy(result)
        scipy_result.x = np.array(final, copy=True)
        scipy_result.fun = float(-log_density)
        scipy_result.jac = np.array(-gradient, copy=True)
    return OptimizationResult(
        target=target,
        sampler_position=final,
        values=decoded,
        init_param=_sampled_values(target, decoded),
        log_density=log_density,
        gradient=gradient,
        success=success,
        status=int(result.status),
        message=message,
        iterations=int(getattr(result, "nit", 0)),
        function_evaluations=int(getattr(result, "nfev", 0)),
        gradient_evaluations=int(getattr(result, "njev", 0)),
        trajectory=np.stack(trajectory),
        scipy_result=scipy_result,
    )


def _residual_functions(target, operation="least_squares"):
    import jax
    import jax.numpy as jnp

    providers = []
    included = []
    ignored = []
    unsupported_likelihood = []
    for term in target._component_terms:
        component = getattr(term, "component", None)
        method = None
        if component is not None:
            method = getattr(component, "jax_residuals", None)
            if method is None:
                method = getattr(component, "residuals_jax", None)
        if method is not None:
            noise = getattr(component, "noise", None)
            data = getattr(component, "data", ())
            required_noise = getattr(noise, "required_parameters", None)
            if callable(required_noise):
                noise_names = set(
                    required_noise(tuple(item.name for item in data))
                )
                sampled_noise = sorted(noise_names & set(target.physical_names))
                if sampled_noise:
                    raise ValueError(
                        f"{operation} requires fixed error scales because "
                        "chi-square alone is reduced by inflating them; fix these "
                        "parameters first: "
                        + ", ".join(sampled_noise)
                    )
            providers.append(method)
            included.append(str(term.label))
        else:
            label = str(term.label)
            ignored.append(label)
            if label == "likelihood" or (
                getattr(component, "likelihood", None) is not None
                and label != "galactic_prior"
            ):
                unsupported_likelihood.append(label)
    if unsupported_likelihood:
        raise TypeError(
            f"{operation} requires likelihood components exposing "
            "jax_residuals(values); unsupported term(s): "
            + ", ".join(unsupported_likelihood)
        )
    if not providers:
        raise TypeError(
            f"{operation} requires at least one likelihood component exposing "
            "jax_residuals(values)"
        )

    guards = target._guards

    def residuals(position):
        values = target.decode(position)
        parts = [jnp.ravel(jnp.asarray(method(values))) for method in providers]
        result = jnp.concatenate(parts)
        if guards:
            valid = jnp.asarray(True)
            for guard in guards:
                valid = valid & jnp.asarray(_call_named(guard, values), dtype=bool)
            result = jnp.where(valid, result, jnp.full_like(result, 1e50))
        return result

    return (
        jax.jit(residuals),
        # Light curves normally have many more residuals than parameters, and
        # moasarc's native engines expose JVPs. Forward-mode therefore avoids
        # one reverse sweep per observation while still materializing only the
        # finite residual-by-parameter matrix required by SciPy LM/TRF.
        jax.jit(jax.jacfwd(residuals)),
        tuple(included),
        tuple(ignored),
    )


class Inference:
    """Unified model-bound namespace for estimation and posterior inference."""

    def __init__(self, model):
        self.model = model

    @staticmethod
    def _enable_x64(enabled):
        if enabled:
            import jax

            jax.config.update("jax_enable_x64", True)

    @staticmethod
    def _target_from_start(target, initial_position):
        if isinstance(initial_position, OptimizationResult):
            if target is not None and target is not initial_position.target:
                raise ValueError("initial_position result belongs to a different compiled target")
            return initial_position.target
        return target

    @staticmethod
    def _sampler_center(target, initial_position):
        if initial_position is None:
            center = np.asarray(target.initial_position, dtype=float)
            center_source = "target_initial_position"
        elif isinstance(initial_position, OptimizationResult):
            center = np.asarray(initial_position.sampler_position, dtype=float)
            center_source = "optimization_result"
        else:
            try:
                center = np.asarray(initial_position, dtype=float)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "initial_position must be a sampler-coordinate vector or "
                    "an OptimizationResult"
                ) from error
            center_source = "sampler_position"
        if center.ndim != 1 or center.shape != (target.dimension,):
            raise ValueError(
                "initial_position has dimension "
                f"{center.shape}, expected {(target.dimension,)}"
            )
        if not np.all(np.isfinite(center)):
            raise ValueError("initial_position must contain only finite values")
        return center, center_source

    def _resolve_target(
        self,
        target=None,
        *,
        initial_values=None,
        parameterization="auto",
        conditional_parallax=None,
        jit=True,
    ):
        if target is not None:
            if not isinstance(target, CompiledTarget):
                raise TypeError("target must be a compiled CompiledTarget")
            if target.model is not self.model:
                raise ValueError("target belongs to a different BayesModel")
            if initial_values is not None or conditional_parallax is not None:
                raise TypeError(
                    "initial_values and conditional_parallax are fixed by a "
                    "precompiled target"
                )
            if parameterization != "auto" and parameterization != target.parameterization:
                raise TypeError("parameterization is fixed by a precompiled target; omit it")
            return target
        return self.model.compile(
            initial_values=initial_values,
            parameterization=parameterization,
            conditional_parallax=conditional_parallax,
            jit=jit,
        )

    def optimize(
        self,
        config: OptimizeConfig | None = None,
        *,
        target: CompiledTarget | None = None,
        initial_values=None,
        parameterization="auto",
        conditional_parallax=None,
        jit=True,
        **options,
    ):
        """Maximize the complete sampler-coordinate posterior density.

        ``target`` may be an already compiled :class:`CompiledTarget`; its
        chart and initial values are then fixed.
        """

        if config is not None and options:
            raise TypeError("provide OptimizeConfig or keyword options, not both")
        config = config or OptimizeConfig(**options)
        if not isinstance(config, OptimizeConfig):
            raise TypeError("config must be OptimizeConfig")
        self._enable_x64(config.x64)
        target = self._resolve_target(
            target,
            initial_values=initial_values,
            parameterization=parameterization,
            conditional_parallax=conditional_parallax,
            jit=jit,
        )
        return _run_optimizer(target, target.initial_position, config)

    def least_squares(
        self,
        config: LeastSquaresConfig | None = None,
        *,
        initial_values=None,
        parameterization="auto",
        conditional_parallax=None,
        jit=True,
        **options,
    ):
        """Minimize declared standardized residuals, excluding all priors."""

        from scipy.optimize import least_squares

        if config is not None and options:
            raise TypeError("provide LeastSquaresConfig or keyword options, not both")
        config = config or LeastSquaresConfig(**options)
        if not isinstance(config, LeastSquaresConfig):
            raise TypeError("config must be LeastSquaresConfig")
        self._enable_x64(config.x64)
        target = self._resolve_target(
            initial_values=initial_values,
            parameterization=parameterization,
            conditional_parallax=conditional_parallax,
            jit=jit,
        )
        residual_fn, jacobian_fn, included, ignored = _residual_functions(target)

        def residuals(position):
            return np.asarray(residual_fn(position), dtype=float)

        def jacobian(position):
            return np.asarray(jacobian_fn(position), dtype=float)

        result = least_squares(
            residuals,
            target.initial_position,
            jac=jacobian,
            method=config.method,
            max_nfev=config.max_nfev,
            ftol=config.ftol,
            xtol=config.xtol,
            gtol=config.gtol,
            x_scale=config.x_scale,
        )
        position = np.asarray(result.x, dtype=float)
        decoded = _numpy_values(target.decode(position))
        return LeastSquaresResult(
            target=target,
            sampler_position=position,
            values=decoded,
            init_param=_sampled_values(target, decoded),
            residuals=np.asarray(result.fun, dtype=float),
            jacobian=np.asarray(result.jac, dtype=float),
            cost=float(result.cost),
            optimality=float(result.optimality),
            success=bool(result.success),
            status=int(result.status),
            message=str(result.message),
            function_evaluations=int(result.nfev),
            jacobian_evaluations=(
                None if result.njev is None else int(result.njev)
            ),
            included_terms=included,
            ignored_terms=ignored,
            scipy_result=result,
        )

    def fisher_laplace(
        self, *, target=None, initial_values=None, parameterization="auto",
        conditional_parallax=None, jit=True, num_draws=1000, seed=0,
    ):
        """Approximate a fixed-error Gaussian residual likelihood at a local mode.

        Residual providers must represent -0.5 * sum(r**2) up to a constant.
        Use J.T @ J for those terms and the exact curvature of the remaining
        log density (including priors and chart Jacobians). The covariance is
        in sampler coordinates, while samples are in physical coordinates.
        """
        import jax
        from ._initial_geometry import prepare_geometry

        if isinstance(num_draws, bool) or not isinstance(num_draws, (int, np.integer)) or num_draws < 1:
            raise ValueError("num_draws must be a positive integer")
        rng = np.random.default_rng(seed)
        self._enable_x64(True)
        target = self._resolve_target(
            target, initial_values=initial_values, parameterization=parameterization,
            conditional_parallax=conditional_parallax, jit=jit,
        )
        residuals, _, included, remaining = _residual_functions(target, "fisher_laplace")
        if set(included).intersection(remaining):
            raise ValueError("residual and non-residual terms must have distinct labels")
        center, scale, _ = prepare_geometry(target, target.initial_position)
        if scale is None:
            scale = np.eye(target.dimension)
        mode = _run_optimizer(
            target, center, OptimizeConfig(maxiter=250, maxls=40, ftol=1e-14, gtol=1e-5),
            initial_covariance=scale, reference_position=center,
        )
        gradient_norm = np.linalg.norm(np.linalg.cholesky(scale).T @ mode.gradient, ord=np.inf)
        if not mode.success or gradient_norm > 0.03:
            raise RuntimeError(f"Fisher-Laplace mode fit failed: {mode.message}, scaled gradient {gradient_norm:g}")
        position = mode.sampler_position
        remaining_potential = target.build_group_potential(lambda label: label not in included)
        other_curvature = np.asarray(jax.hessian(remaining_potential)(position))

        # Central differences also work for engines providing reverse-mode AD only.
        def covariance_at_step(fraction):
            steps = fraction * np.sqrt(np.diag(scale))
            columns = []
            for step, delta in zip(steps, np.diag(steps)):
                plus = np.asarray(residuals(position + delta))
                minus = np.asarray(residuals(position - delta))
                columns.append((plus - minus) / (2 * step))
            jacobian = np.column_stack(columns)
            information = jacobian.T @ jacobian + other_curvature
            if not np.isfinite(information).all():
                raise ValueError("nonfinite Fisher-Laplace information at the fitted mode")
            lower = np.linalg.cholesky((information + information.T) / 2)
            inverse = np.linalg.solve(lower, np.eye(target.dimension))
            return inverse.T @ inverse

        coarse = covariance_at_step(0.005)
        covariance = covariance_at_step(0.0025)
        width_change = np.max(np.abs(np.sqrt(np.diag(coarse) / np.diag(covariance)) - 1))
        draws = position + rng.normal(size=(num_draws, target.dimension)) @ np.linalg.cholesky(covariance).T
        return FisherLaplaceResult(
            target, mode, covariance, draws, target.decode_samples(draws),
            {
                "backend": "moasarc",
                "curvature": "gauss_newton_with_prior",
                "scaled_gradient_norm": float(gradient_norm),
                "relative_width_change": float(width_change),
            },
        )

    def svi(
        self,
        config: SVIConfig | None = None,
        *,
        target: CompiledTarget | None = None,
        init: FisherLaplaceResult | None = None,
        initial_position=None,
        initial_covariance=None,
        initial_values=None,
        parameterization="auto",
        conditional_parallax=None,
        jit=True,
        **options,
    ):
        """Fit NumPyro's AutoMultivariateNormal to the compiled sampler density.

        Pass a FisherLaplaceResult as init to reuse its target, local mode,
        and positive-definite covariance. An explicit sampler-coordinate
        position and covariance are also supported.
        """
        if config is not None and options:
            raise TypeError("provide SVIConfig or keyword options, not both")
        config = config or SVIConfig(**options)
        if not isinstance(config, SVIConfig):
            raise TypeError("config must be SVIConfig")
        self._enable_x64(config.x64)
        if init is not None:
            if not isinstance(init, FisherLaplaceResult):
                raise TypeError("SVI init must be a FisherLaplaceResult")
            if initial_position is not None or initial_covariance is not None:
                raise TypeError("init already supplies the initial position and covariance")
            initial_position = init.mode
        target = self._target_from_start(target, initial_position)
        target = self._resolve_target(
            target,
            initial_values=initial_values,
            parameterization=parameterization,
            conditional_parallax=conditional_parallax,
            jit=jit,
        )
        if target.dimension == 0:
            raise ValueError("SVI requires at least one sampled coordinate")
        center, _ = self._sampler_center(target, initial_position)
        if init is not None:
            covariance = init.covariance
        elif initial_covariance is None:
            covariance = np.eye(target.dimension)
        else:
            covariance = _coerce_initial_covariance(
                initial_covariance, target.dimension, config, target.coordinate_names
            )
        return _fit_gaussian(target, center, covariance, config)

    def nuts(
        self,
        config=None,
        *,
        init=None,
        init_param=None,
        initializer_options=None,
        target: CompiledTarget | None = None,
        **options,
    ):
        """Run NUTS, optionally initialized by optimization or SVI.

        Set ``num_chains`` for the total chain count and ``jobs`` for the
        number of independent chain processes to run at once. The default
        ``jobs=1`` runs the chains in order in the current process.
        ``output_dir`` selects the directory for per-chain live draws, logs and
        mass-matrix updates. The default creates a run under ``moasarc_runs/``.

        ``target`` runs NUTS on an already compiled target (its chart and
        initial values are fixed) and is also handed to a string initializer.
        """

        from .hmc import NUTS, NUTSConfig

        if config is not None and options:
            raise TypeError("provide NUTSConfig or keyword options, not both")
        nuts_config = config or NUTSConfig(**options)
        if not isinstance(nuts_config, NUTSConfig):
            raise TypeError("config must be NUTSConfig")
        if init_param is not None:
            if nuts_config.init_param:
                raise TypeError("init_param was provided in both config and call")
            nuts_config = replace(nuts_config, init_param=init_param)
        initializer_options = dict(initializer_options or {})
        if target is not None:
            self._resolve_target(target)
            if nuts_config.init_param:
                raise TypeError("target cannot be combined with init_param")
            if initializer_options.get("target", target) is not target:
                raise ValueError("initializer target differs from the supplied compiled target")
            initializer_options["target"] = target
        if init is None:
            return NUTS(
                self.model if target is None else target, config=nuts_config
            ).run()
        if isinstance(init, str):
            name = init.lower().replace("-", "_")
            start_target = self._target_from_start(
                initializer_options.get("target"), initializer_options.get("initial_position")
            )
            if start_target is None:
                initializer_options.setdefault("initial_values", nuts_config.init_param or None)
                initializer_options.setdefault("parameterization", nuts_config.parameterization)
            elif nuts_config.init_param:
                raise TypeError("a precompiled target cannot be combined with NUTS init_param")
            use_defaults = initializer_options.get("config") is None
            if name == "optimize":
                initialized = self.optimize(**initializer_options)
            elif name == "svi":
                if use_defaults:
                    initializer_options.setdefault("num_draws", max(nuts_config.num_chains, 128))
                    initializer_options.setdefault("seed", nuts_config.seed)
                initialized = self.svi(**initializer_options)
            else:
                raise ValueError("init must be 'optimize', 'svi', or a result")
        elif isinstance(init, (OptimizationResult, SVIResult)):
            initialized = init
        else:
            raise TypeError(
                "init must be 'optimize', 'svi', OptimizationResult, "
                "SVIResult, or None"
            )
        if getattr(initialized.target, "model", None) is not self.model:
            raise ValueError("initializer result belongs to a different BayesModel")
        if target is not None and initialized.target is not target:
            raise ValueError("initializer result belongs to a different compiled target")
        if isinstance(initialized, OptimizationResult):
            initial_positions = initialized.sampler_position
            initial_metric = nuts_config.inverse_mass_matrix
        else:
            initial_positions = initialized.initial_positions(nuts_config.num_chains)
            initial_metric = nuts_config.inverse_mass_matrix
            if initial_metric is None and getattr(
                nuts_config, "fisher_metric", None
            ) is None:
                initial_metric = (
                    initialized.covariance
                    if nuts_config.dense_mass
                    else np.diag(initialized.covariance)
                )
        prepared_config = replace(
            nuts_config,
            init_param={},
            init_positions=initial_positions,
            inverse_mass_matrix=initial_metric,
        )
        result = NUTS(initialized.target, config=prepared_config).run()
        result.initializer = initialized
        result.diagnostics["initializer"] = type(initialized).__name__
        if nuts_config.inverse_mass_matrix is None and nuts_config.fisher_metric is None:
            if isinstance(initialized, SVIResult):
                result.diagnostics["initializer_metric"] = "svi_covariance"
        return result

    def smc(
        self, starts=None, config=None, *, branch_results=None, nuts_config=None,
        target: CompiledTarget | None = None, parameterization=None, **options,
    ):
        """Sample a compiled posterior with tempered SMC and NUTS rejuvenation.

        Supply ``starts`` as physical parameter dictionaries, optimization
        results, or vectors in the common sampler chart. ``nuts_config``
        configures the NUTS fit at each start and ``config`` configures SMC.
        Without an explicit target or parameterization, an optimization
        result supplies the common compiled target.
        Alternatively supply completed ``branch_results`` on the same
        compiled target to reuse their draws, adaptation and cadence plans.
        """
        from .hmc import HMCResult, NUTSConfig
        from .smc import SMCConfig, _completed_attempt, run_smc

        if config is not None and options:
            raise TypeError("provide SMCConfig or keyword options, not both")
        config = SMCConfig(**options) if config is None else config
        if not isinstance(config, SMCConfig):
            raise TypeError("config must be SMCConfig")
        if nuts_config is not None:
            if not isinstance(nuts_config, NUTSConfig):
                raise TypeError("nuts_config must be NUTSConfig")
            if branch_results is not None:
                raise TypeError("nuts_config is only used when fitting branches from starts")
            if nuts_config.init_param or nuts_config.init_positions is not None:
                raise TypeError("pass branch positions through starts")
        self._enable_x64(True)
        chart = "auto" if parameterization is None else parameterization
        if branch_results is not None:
            if starts is not None:
                raise ValueError("provide starts or completed branch_results")
            branch_results = (branch_results,) if isinstance(branch_results, HMCResult) else tuple(branch_results)
            if not branch_results:
                raise ValueError("branch_results must contain at least one completed NUTS fit")
            first_target = _completed_attempt(branch_results[0]).target
            target = self._resolve_target(first_target if target is None else target, parameterization=chart)
            return run_smc(target, (), config, branch_results=branch_results)
        if starts is None:
            starts = ()
        elif isinstance(starts, (Mapping, OptimizationResult)):
            starts = (starts,)
        else:
            starts = tuple(starts)
            if not starts:
                raise ValueError("SMC starts must contain at least one initial position")
            if all(np.isscalar(value) or getattr(value, "ndim", None) == 0 for value in starts):
                starts = (starts,)
        physical_starts = []
        for start in starts:
            if isinstance(start, OptimizationResult):
                if start.target.model is not self.model:
                    raise ValueError("optimization result belongs to a different BayesModel")
                if target is None and parameterization is None:
                    target = start.target
                start = start.init_param
            physical_starts.append(start)
        starts = physical_starts
        first = starts[0] if starts and isinstance(starts[0], Mapping) and target is None else None
        if target is None and parameterization is None and nuts_config is not None:
            chart = nuts_config.parameterization
        target = self._resolve_target(target, initial_values=first, parameterization=chart)
        if not starts:
            starts = (target.initial_position,)
        if any(isinstance(start, Mapping) for start in starts):
            defaults = {
                name: float(value) for name, value in target.decode(target.initial_position).items()
                if name in target.physical_names
            }
            positions = []
            for start in starts:
                if isinstance(start, Mapping):
                    unknown = set(start) - set(defaults)
                    if unknown:
                        raise ValueError(f"SMC start refers to unknown parameters: {sorted(unknown)}")
                    start = target.encode({**defaults, **start})
                positions.append(start)
            starts = positions
        return run_smc(target, starts, config, nuts_config=nuts_config)


__all__ = [
    "Inference",
    "FisherLaplaceResult",
    "LeastSquaresConfig",
    "LeastSquaresResult",
    "OptimizationResult",
    "OptimizeConfig",
    "SVIConfig",
    "SVIResult",
]
