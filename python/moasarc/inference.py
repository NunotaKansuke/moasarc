"""Model-bound inference procedures for optimization and initialization."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any

import numpy as np

from .target import CompiledTarget, _call_named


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


@dataclass(frozen=True)
class PathfinderConfig:
    """Configuration for L-BFGS-path Gaussian posterior approximation."""

    num_paths: int = 4
    num_draws: int = 1000
    draws_per_path: int = 1000
    num_elbo_draws: int = 5
    maxiter: int = 1000
    history_size: int = 10
    seed: int = 0
    init_scale: float = 2.0
    gtol: float = 1e-6
    ftol: float = 1e-10
    maxls: int = 20
    curvature_tolerance: float = 1e-10
    eigenvalue_floor: float = 1e-8
    eigenvalue_ceiling: float = 1e8
    x64: bool = True

    def __post_init__(self):
        for name in (
            "num_paths",
            "num_draws",
            "draws_per_path",
            "num_elbo_draws",
            "maxiter",
            "history_size",
            "maxls",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if isinstance(self.seed, bool) or int(self.seed) != self.seed:
            raise ValueError("seed must be an integer")
        object.__setattr__(self, "seed", int(self.seed))
        for name in (
            "init_scale",
            "gtol",
            "ftol",
            "curvature_tolerance",
            "eigenvalue_floor",
            "eigenvalue_ceiling",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        if self.eigenvalue_ceiling < self.eigenvalue_floor:
            raise ValueError("eigenvalue_ceiling must be at least eigenvalue_floor")
        if not isinstance(self.x64, (bool, np.bool_)):
            raise TypeError("x64 must be boolean")


@dataclass
class PathfinderPath:
    """Selected Gaussian and optimization trace for one Pathfinder run."""

    index: int
    start: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    elbo: float
    selected_iteration: int
    optimization: OptimizationResult
    sampler_draws: np.ndarray
    log_q: np.ndarray
    candidate_elbos: np.ndarray

    def __post_init__(self):
        self.start = _readonly(self.start, ndim=1)
        self.mean = _readonly(self.mean, ndim=1)
        self.covariance = _readonly(self.covariance, ndim=2)
        self.sampler_draws = _readonly(self.sampler_draws, ndim=2)
        self.log_q = _readonly(self.log_q, ndim=1)
        self.candidate_elbos = _readonly(self.candidate_elbos, ndim=1)


@dataclass
class PathfinderResult:
    """Approximate posterior draws produced by one or more L-BFGS paths."""

    target: CompiledTarget = field(repr=False)
    sampler_positions: np.ndarray
    covariance: np.ndarray
    samples: dict[str, np.ndarray]
    log_density: np.ndarray
    log_importance_weights: np.ndarray
    paths: list[PathfinderPath]
    diagnostics: dict[str, Any]

    def __post_init__(self):
        self.sampler_positions = _readonly(self.sampler_positions, ndim=2)
        self.covariance = _readonly(self.covariance, ndim=2)
        if self.covariance.shape != (
            self.sampler_positions.shape[1],
            self.sampler_positions.shape[1],
        ):
            raise ValueError("Pathfinder covariance does not match draw dimension")
        self.log_density = _readonly(self.log_density, ndim=1)
        self.log_importance_weights = _readonly(
            self.log_importance_weights, ndim=1
        )

    @property
    def init_param(self):
        if not self.samples:
            return {}
        return {
            name: float(np.asarray(value)[0])
            for name, value in self.samples.items()
            if np.asarray(value).ndim == 1
        }

    def initial_positions(self, num_chains):
        if isinstance(num_chains, bool) or int(num_chains) != num_chains or num_chains < 1:
            raise ValueError("num_chains must be a positive integer")
        num_chains = int(num_chains)
        if self.sampler_positions.shape[0] < num_chains:
            raise ValueError(
                "Pathfinder produced fewer draws than requested NUTS chains"
            )
        positions = np.array(self.sampler_positions[:num_chains], copy=True)
        if num_chains == 1:
            return positions[0]
        return positions


class _Objective:
    def __init__(self, target):
        self.target = target
        self.cache_x = None
        self.cache_value = None
        self.cache_gradient = None
        self.nonfinite_evaluations = 0

    def evaluate(self, position):
        position = np.asarray(position, dtype=float)
        if self.cache_x is not None and np.array_equal(position, self.cache_x):
            return self.cache_value, self.cache_gradient
        value, gradient = self.target.value_and_grad(position)
        value = float(np.asarray(value))
        gradient = np.asarray(gradient, dtype=float)
        if not math.isfinite(value) or not np.all(np.isfinite(gradient)):
            self.nonfinite_evaluations += 1
            objective = 1e100
            objective_gradient = np.zeros_like(position)
        else:
            objective = -value
            objective_gradient = -gradient
        self.cache_x = np.array(position, copy=True)
        self.cache_value = float(objective)
        self.cache_gradient = np.array(objective_gradient, copy=True)
        return self.cache_value, self.cache_gradient


def _run_optimizer(target, start, config):
    from scipy.optimize import minimize

    objective = _Objective(target)
    start = np.asarray(start, dtype=float)
    trajectory = [np.array(start, copy=True)]

    def callback(position):
        trajectory.append(np.array(position, dtype=float, copy=True))

    result = minimize(
        objective.evaluate,
        start,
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
    final = np.asarray(result.x, dtype=float)
    if not np.array_equal(trajectory[-1], final):
        trajectory.append(np.array(final, copy=True))
    log_density, gradient = target.value_and_grad(final)
    log_density = float(np.asarray(log_density))
    gradient = np.asarray(gradient, dtype=float)
    decoded = _numpy_values(target.decode(final))
    success = bool(
        result.success
        and math.isfinite(log_density)
        and np.all(np.isfinite(gradient))
    )
    message = str(result.message)
    if objective.nonfinite_evaluations:
        message += f"; non-finite trial evaluations={objective.nonfinite_evaluations}"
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
        scipy_result=result,
    )


def _residual_functions(target):
    import jax
    import jax.numpy as jnp

    providers = []
    included = []
    ignored = []
    unsupported_likelihood = []
    for term in sorted(target.model._terms, key=lambda item: item.priority):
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
                        "least_squares cannot optimize sampled error scales because "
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
            "least_squares requires likelihood components exposing "
            "jax_residuals(values); unsupported term(s): "
            + ", ".join(unsupported_likelihood)
        )
    if not providers:
        raise TypeError(
            "least_squares requires at least one likelihood component exposing "
            "jax_residuals(values)"
        )

    guards = tuple(target.model._guards)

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
        # MOASARC's native engines expose JVPs. Forward-mode therefore avoids
        # one reverse sweep per observation while still materializing only the
        # finite residual-by-parameter matrix required by SciPy LM/TRF.
        jax.jit(jax.jacfwd(residuals)),
        tuple(included),
        tuple(ignored),
    )


def _lbfgs_covariance(points, objective, iteration, config):
    start = max(0, iteration - config.history_size)
    pairs = []
    for index in range(start, iteration):
        left = points[index]
        right = points[index + 1]
        _left_value, left_gradient = objective.evaluate(left)
        _right_value, right_gradient = objective.evaluate(right)
        step = right - left
        gradient_step = right_gradient - left_gradient
        curvature = float(np.dot(step, gradient_step))
        scale = float(np.linalg.norm(step) * np.linalg.norm(gradient_step))
        if curvature > config.curvature_tolerance * max(
            scale, np.finfo(float).tiny
        ):
            pairs.append((step, gradient_step))

    dimension = points.shape[1]
    if pairs:
        step, gradient_step = pairs[-1]
        gamma = float(np.dot(step, gradient_step) / np.dot(gradient_step, gradient_step))
        gamma = float(np.clip(gamma, config.eigenvalue_floor, config.eigenvalue_ceiling))
    else:
        gamma = 1.0
    covariance = gamma * np.eye(dimension)
    identity = np.eye(dimension)
    for step, gradient_step in pairs:
        rho = 1.0 / float(np.dot(step, gradient_step))
        left = identity - rho * np.outer(step, gradient_step)
        covariance = left @ covariance @ left.T + rho * np.outer(step, step)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(
        eigenvalues, config.eigenvalue_floor, config.eigenvalue_ceiling
    )
    covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
    return 0.5 * (covariance + covariance.T)


def _normal_logpdf(draws, mean, covariance):
    draws = np.atleast_2d(np.asarray(draws, dtype=float))
    chol = np.linalg.cholesky(covariance)
    standardized = np.linalg.solve(chol, (draws - mean).T)
    quadratic = np.sum(standardized**2, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (mean.size * np.log(2.0 * np.pi) + logdet + quadratic)


def _draw_normal(rng, mean, covariance, count):
    chol = np.linalg.cholesky(covariance)
    return mean + rng.normal(size=(count, mean.size)) @ chol.T


def _target_log_density(target, draws):
    values = np.empty(len(draws), dtype=float)
    for index, draw in enumerate(draws):
        values[index] = float(np.asarray(target.log_density(draw)))
    return values


def _logsumexp(values, axis=None):
    values = np.asarray(values, dtype=float)
    maximum = np.max(values, axis=axis, keepdims=True)
    finite = np.isfinite(maximum)
    shifted = np.where(finite, values - maximum, -np.inf)
    result = maximum + np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    result = np.where(finite, result, -np.inf)
    return np.squeeze(result, axis=axis)


def _weighted_indices(rng, log_weights, count):
    log_weights = np.asarray(log_weights, dtype=float)
    finite = np.flatnonzero(np.isfinite(log_weights))
    if finite.size == 0:
        raise RuntimeError("all Pathfinder importance weights are non-finite")
    if count <= finite.size:
        uniforms = np.clip(rng.uniform(size=finite.size), np.finfo(float).tiny, 1.0)
        keys = log_weights[finite] - np.log(-np.log(uniforms))
        return finite[np.argpartition(keys, -count)[-count:]]
    normalized = np.exp(log_weights[finite] - _logsumexp(log_weights[finite]))
    return rng.choice(finite, size=count, replace=True, p=normalized)


class Inference:
    """Unified model-bound namespace for estimation and posterior inference."""

    def __init__(self, model):
        self.model = model

    @staticmethod
    def _enable_x64(enabled):
        if enabled:
            import jax

            jax.config.update("jax_enable_x64", True)

    def _compile(
        self,
        *,
        initial_values=None,
        parameterization="auto",
        conditional_parallax=None,
        jit=True,
    ):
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
        initial_values=None,
        parameterization="auto",
        conditional_parallax=None,
        jit=True,
        **options,
    ):
        """Maximize the complete sampler-coordinate posterior density."""

        if config is not None and options:
            raise TypeError("provide OptimizeConfig or keyword options, not both")
        config = config or OptimizeConfig(**options)
        if not isinstance(config, OptimizeConfig):
            raise TypeError("config must be OptimizeConfig")
        self._enable_x64(config.x64)
        target = self._compile(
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
        target = self._compile(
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

    def pathfinder(
        self,
        config: PathfinderConfig | None = None,
        *,
        initial_values=None,
        parameterization="auto",
        conditional_parallax=None,
        jit=True,
        **options,
    ):
        """Approximate the posterior along one or more L-BFGS paths."""

        if config is not None and options:
            raise TypeError("provide PathfinderConfig or keyword options, not both")
        config = config or PathfinderConfig(**options)
        if not isinstance(config, PathfinderConfig):
            raise TypeError("config must be PathfinderConfig")
        self._enable_x64(config.x64)
        target = self._compile(
            initial_values=initial_values,
            parameterization=parameterization,
            conditional_parallax=conditional_parallax,
            jit=jit,
        )
        center = np.asarray(target.initial_position, dtype=float)
        center_check = target.check_gradients(center)
        if not center_check.finite:
            raise RuntimeError("Pathfinder requires a finite compiled initial position")
        rng = np.random.default_rng(config.seed)
        paths = []
        optimize_config = OptimizeConfig(
            maxiter=config.maxiter,
            history_size=config.history_size,
            gtol=config.gtol,
            ftol=config.ftol,
            maxls=config.maxls,
            x64=config.x64,
        )
        for path_index in range(config.num_paths):
            start = None
            for attempt in range(12):
                scale = config.init_scale * (0.5 ** (attempt // 3))
                candidate = center + rng.normal(scale=scale, size=center.size)
                if target.check_gradients(candidate).finite:
                    start = candidate
                    break
            if start is None:
                start = np.array(center, copy=True)
            optimization = _run_optimizer(target, start, optimize_config)
            points = optimization.trajectory
            objective = _Objective(target)
            candidate_elbos = np.full(points.shape[0], -np.inf, dtype=float)
            candidates = []
            for iteration, point in enumerate(points):
                _value, gradient = objective.evaluate(point)
                covariance = _lbfgs_covariance(points, objective, iteration, config)
                mean = point - covariance @ gradient
                draws = _draw_normal(rng, mean, covariance, config.num_elbo_draws)
                log_p = _target_log_density(target, draws)
                log_q = _normal_logpdf(draws, mean, covariance)
                finite = np.isfinite(log_p) & np.isfinite(log_q)
                if np.all(finite):
                    candidate_elbos[iteration] = float(
                        np.mean(log_p[finite] - log_q[finite])
                    )
                candidates.append((mean, covariance))
            if not np.any(np.isfinite(candidate_elbos)):
                raise RuntimeError(
                    f"Pathfinder path {path_index} produced no finite ELBO estimate"
                )
            selected = int(np.nanargmax(candidate_elbos))
            mean, covariance = candidates[selected]
            path_draw_count = config.draws_per_path
            if config.num_paths == 1:
                path_draw_count = max(path_draw_count, config.num_draws)
            draws = _draw_normal(rng, mean, covariance, path_draw_count)
            log_q = _normal_logpdf(draws, mean, covariance)
            paths.append(
                PathfinderPath(
                    index=path_index,
                    start=start,
                    mean=mean,
                    covariance=covariance,
                    elbo=float(candidate_elbos[selected]),
                    selected_iteration=selected,
                    optimization=optimization,
                    sampler_draws=draws,
                    log_q=log_q,
                    candidate_elbos=candidate_elbos,
                )
            )

        pool = np.concatenate([path.sampler_draws for path in paths], axis=0)
        log_p_pool = _target_log_density(target, pool)
        mixture_terms = np.stack(
            [_normal_logpdf(pool, path.mean, path.covariance) for path in paths],
            axis=0,
        )
        log_mixture = _logsumexp(mixture_terms, axis=0) - np.log(len(paths))
        pool_log_weights = log_p_pool - log_mixture
        if config.num_paths == 1:
            selected = np.arange(config.num_draws)
        else:
            selected = _weighted_indices(rng, pool_log_weights, config.num_draws)
        positions = pool[selected]
        log_density = log_p_pool[selected]
        selected_log_weights = pool_log_weights[selected]
        samples = target.decode_samples(positions)
        normalized = np.exp(pool_log_weights - _logsumexp(pool_log_weights))
        effective_sample_size = float(1.0 / np.sum(normalized**2))
        if config.num_paths == 1:
            covariance = np.array(paths[0].covariance, copy=True)
        else:
            weighted_mean = np.sum(normalized[:, None] * pool, axis=0)
            centered = pool - weighted_mean
            covariance = (centered * normalized[:, None]).T @ centered
            eigenvalues, eigenvectors = np.linalg.eigh(
                0.5 * (covariance + covariance.T)
            )
            eigenvalues = np.clip(
                eigenvalues,
                config.eigenvalue_floor,
                config.eigenvalue_ceiling,
            )
            covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
            covariance = 0.5 * (covariance + covariance.T)
        diagnostics = {
            "num_paths": config.num_paths,
            "pool_size": int(pool.shape[0]),
            "importance_resampling": (
                "none_single_path"
                if config.num_paths == 1
                else (
                    "raw_mixture_without_replacement"
                    if config.num_draws
                    <= np.count_nonzero(np.isfinite(pool_log_weights))
                    else "raw_mixture_with_replacement"
                )
            ),
            "importance_effective_sample_size": effective_sample_size,
            "path_elbos": [float(path.elbo) for path in paths],
            "coordinate_names": list(target.coordinate_names),
        }
        return PathfinderResult(
            target=target,
            sampler_positions=positions,
            covariance=covariance,
            samples=samples,
            log_density=log_density,
            log_importance_weights=selected_log_weights,
            paths=paths,
            diagnostics=diagnostics,
        )

    def nuts(
        self,
        config=None,
        *,
        init=None,
        init_param=None,
        initializer_options=None,
        **options,
    ):
        """Run NUTS, optionally initialized by optimization or Pathfinder."""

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
        if init is None:
            return NUTS(self.model, config=nuts_config).run()
        if isinstance(init, str):
            name = init.lower().replace("-", "_")
            if name == "optimize":
                initialized = self.optimize(
                    initial_values=nuts_config.init_param or None,
                    parameterization=nuts_config.parameterization,
                    **initializer_options,
                )
            elif name == "pathfinder":
                initializer_options.setdefault(
                    "num_draws", max(nuts_config.num_chains, 1)
                )
                initializer_options.setdefault(
                    "draws_per_path", max(nuts_config.num_chains, 32)
                )
                initialized = self.pathfinder(
                    initial_values=nuts_config.init_param or None,
                    parameterization=nuts_config.parameterization,
                    **initializer_options,
                )
            else:
                raise ValueError("init must be 'optimize', 'pathfinder', or a result")
        elif isinstance(init, (OptimizationResult, PathfinderResult)):
            initialized = init
        else:
            raise TypeError(
                "init must be 'optimize', 'pathfinder', OptimizationResult, "
                "PathfinderResult, or None"
            )
        if initialized.target.model is not self.model:
            raise ValueError("initializer result belongs to a different BayesModel")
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
        if isinstance(initialized, PathfinderResult):
            result.diagnostics["initializer_metric"] = "pathfinder_covariance"
        return result


__all__ = [
    "Inference",
    "LeastSquaresConfig",
    "LeastSquaresResult",
    "OptimizationResult",
    "OptimizeConfig",
    "PathfinderConfig",
    "PathfinderPath",
    "PathfinderResult",
]
