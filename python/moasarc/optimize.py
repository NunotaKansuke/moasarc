"""Local optimizers for posterior and least-squares microlensing fits.

The local methods intentionally operate in a model's optimizer coordinates.
That preserves transforms such as ``log_rho`` and makes their bounds the same
ones used by samplers.  SciPy is an optional dependency; Minuit additionally
requires ``iminuit``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ._moasarc import optimize as _native


Result = _native.Result
DifferentialEvolution = _native.DifferentialEvolution


@dataclass(frozen=True)
class LocalResult:
    """Backend-neutral result returned by local Python optimizers."""

    position: list[float]
    value: float
    iterations: int
    converged: bool
    message: str


def _scipy_optimize():
    try:
        from scipy import optimize
    except ImportError as exc:
        raise ImportError(
            "local optimizers require scipy; install moasarc[optimizers]"
        ) from exc
    return optimize


def _initial_and_bounds(problem, initial):
    x0 = np.asarray(initial, dtype=float)
    if x0.ndim != 1 or not len(x0) or not np.all(np.isfinite(x0)):
        raise ValueError("initial must be a non-empty finite one-dimensional vector")
    dimension = problem.n_params() if hasattr(problem, "n_params") else problem.dimension()
    if len(x0) != dimension:
        raise ValueError("initial position dimension does not match problem")
    raw_bounds = getattr(problem, "optimizer_bounds", None)
    raw_bounds = raw_bounds() if callable(raw_bounds) else raw_bounds
    if raw_bounds is None:
        raw_bounds = problem.bounds()
        raw_bounds = [(item.lower, item.upper) for item in raw_bounds]
    lower, upper = np.asarray(raw_bounds, dtype=float).T
    if lower.shape != x0.shape or np.any(lower >= upper):
        raise ValueError("problem has invalid optimizer bounds")
    return np.clip(x0, lower, upper), list(zip(lower, upper)), lower, upper


def _objective(problem, lower, upper):
    scale = 1.0e100

    def objective(position):
        position = np.asarray(position, dtype=float)
        if not np.all(np.isfinite(position)) or np.any(position < lower) or np.any(position > upper):
            return scale
        value = float(problem.log_prob(position.tolist()))
        return -value if math.isfinite(value) else scale

    return objective


class _Minimize:
    method = None

    def __init__(self, initial, *, max_iterations=1000, tolerance=None, options=None):
        self.initial = initial
        self.max_iterations = int(max_iterations)
        self.tolerance = tolerance
        self.options = dict(options or {})
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")

    def maximize(self, problem):
        scipy = _scipy_optimize()
        initial, bounds, lower, upper = _initial_and_bounds(problem, self.initial)
        scale = upper - lower
        normalized_initial = (initial - lower) / scale
        normalized_bounds = [(0.0, 1.0)] * len(initial)
        options = {"maxiter": self.max_iterations, **self.options}
        best_position = initial.copy()
        best_value = float(problem.log_prob(best_position.tolist()))

        def normalized_objective(position):
            position = np.asarray(position, dtype=float)
            physical = lower + position * scale
            if np.any(position < 0.0) or np.any(position > 1.0):
                return 1.0e100
            value = float(problem.log_prob(physical.tolist()))
            nonlocal best_position, best_value
            if math.isfinite(value) and value > best_value:
                best_position = physical.copy()
                best_value = value
            return -value if math.isfinite(value) else 1.0e100

        result = scipy.minimize(
            normalized_objective, normalized_initial, method=self.method,
            bounds=normalized_bounds, tol=self.tolerance, options=options,
        )
        position = best_position
        value = best_value
        return LocalResult(
            position.tolist(), value, int(getattr(result, "nit", 0)),
            bool(result.success), str(result.message),
        )


class NelderMead(_Minimize):
    """Bounded Nelder--Mead optimization of ``-Model.log_prob``."""

    method = "Nelder-Mead"


class Powell(_Minimize):
    """Bounded modified-Powell optimization of ``-Model.log_prob``."""

    method = "Powell"


class CMAES:
    """Bounded covariance-matrix-adaptation evolution strategy.

    Every generation is submitted through ``log_prob_batch`` when available,
    so expensive finite-source curves are evaluated as one candidate batch.
    Coordinates are normalized to their optimizer bounds internally; ``sigma``
    is therefore a fraction of the full prior width.
    """

    def __init__(self, initial, *, sigma=0.2, population_size=None,
                 max_iterations=1000, tolerance=1.0e-6, seed=0):
        self.initial = initial
        self.sigma = float(sigma)
        self.population_size = population_size
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.seed = int(seed)
        if not (self.sigma > 0.0 and self.max_iterations > 0 and self.tolerance > 0.0):
            raise ValueError("sigma, max_iterations, and tolerance must be positive")

    def maximize(self, problem):
        initial, _bounds, lower, upper = _initial_and_bounds(problem, self.initial)
        scale = upper - lower
        mean = (initial - lower) / scale
        dimension = len(mean)
        population = self.population_size or (4 + int(3 * np.log(dimension)))
        if population < 4:
            raise ValueError("population_size must be at least 4")
        mu = population // 2
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights /= np.sum(weights)
        mu_eff = 1.0 / np.sum(weights**2)
        cc = (4.0 + mu_eff / dimension) / (dimension + 4.0 + 2.0 * mu_eff / dimension)
        cs = (mu_eff + 2.0) / (dimension + mu_eff + 5.0)
        c1 = 2.0 / ((dimension + 1.3)**2 + mu_eff)
        cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) /
                  ((dimension + 2.0)**2 + mu_eff))
        damps = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (dimension + 1.0)) - 1.0) + cs
        expected_norm = np.sqrt(dimension) * (1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension**2))
        covariance = np.eye(dimension)
        path_c = np.zeros(dimension)
        path_sigma = np.zeros(dimension)
        sigma = self.sigma
        rng = np.random.default_rng(self.seed)
        best = initial.copy()
        best_value = float(problem.log_prob(best.tolist()))

        for iteration in range(1, self.max_iterations + 1):
            eigenvalues, basis = np.linalg.eigh(covariance)
            transform = basis @ np.diag(np.sqrt(np.maximum(eigenvalues, 1.0e-20))) @ basis.T
            normals = rng.standard_normal((population, dimension))
            steps = normals @ transform.T
            normalized = np.clip(mean + sigma * steps, 0.0, 1.0)
            rows = (lower + normalized * scale).tolist()
            batch = getattr(problem, "log_prob_batch", None)
            values = np.asarray(batch(rows) if batch is not None else [problem.log_prob(row) for row in rows], dtype=float)
            order = np.argsort(np.where(np.isfinite(values), values, -np.inf))[::-1]
            if np.isfinite(values[order[0]]) and values[order[0]] > best_value:
                best_value = float(values[order[0]])
                best = np.asarray(rows[order[0]], dtype=float)
            selected = normalized[order[:mu]]
            old_mean = mean
            mean = weights @ selected
            displacement = (mean - old_mean) / sigma
            inverse_transform = basis @ np.diag(1.0 / np.sqrt(np.maximum(eigenvalues, 1.0e-20))) @ basis.T
            path_sigma = (1.0 - cs) * path_sigma + np.sqrt(cs * (2.0 - cs) * mu_eff) * (inverse_transform @ displacement)
            norm_path = np.linalg.norm(path_sigma)
            sigma *= np.exp((cs / damps) * (norm_path / expected_norm - 1.0))
            h_sigma = norm_path / np.sqrt(1.0 - (1.0 - cs)**(2.0 * iteration)) < (1.4 + 2.0 / (dimension + 1.0)) * expected_norm
            path_c = (1.0 - cc) * path_c + (float(h_sigma) * np.sqrt(cc * (2.0 - cc) * mu_eff) * displacement)
            centered = (selected - old_mean) / sigma
            covariance = ((1.0 - c1 - cmu) * covariance + c1 * np.outer(path_c, path_c)
                          + cmu * (centered.T * weights) @ centered)
            covariance = 0.5 * (covariance + covariance.T)
            if sigma * np.sqrt(np.max(np.diag(covariance))) <= self.tolerance:
                return LocalResult(best.tolist(), best_value, iteration, True, "CMA-ES step tolerance reached")
        return LocalResult(best.tolist(), best_value, self.max_iterations, False, "maximum iterations reached")


class LevenbergMarquardt:
    """Bounded trust-region least squares on ``Model.residuals(theta)``.

    This is the appropriate local fitter for a Gaussian light-curve model.
    It minimizes the profiled standardized photometric residuals, rather than
    treating an arbitrary posterior (with scientific priors) as least squares.
    """

    def __init__(self, initial, *, max_iterations=1000, tolerance=1.0e-8,
                 diff_step=None, method="trf"):
        self.initial = initial
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.diff_step = diff_step
        self.method = str(method)
        if self.max_iterations < 1 or self.tolerance <= 0.0:
            raise ValueError("max_iterations and tolerance must be positive")
        if self.method not in {"trf", "dogbox", "lm"}:
            raise ValueError("method must be 'trf', 'dogbox', or 'lm'")

    def maximize(self, problem):
        scipy = _scipy_optimize()
        initial, bounds, lower, upper = _initial_and_bounds(problem, self.initial)
        template = np.asarray(problem.residuals(initial.tolist()), dtype=float)
        if template.ndim != 1 or not len(template):
            raise RuntimeError("LevenbergMarquardt requires problem.residuals(theta)")

        # Work in unit-box coordinates. Microlensing fits mix Julian dates,
        # order-unity geometry and ~1e-3 orbital rates; finite differences in
        # raw physical coordinates otherwise produce a badly scaled Jacobian.
        scale = upper - lower
        normalized_initial = (initial - lower) / scale

        def residuals(position):
            physical = lower + np.asarray(position, dtype=float) * scale
            values = np.asarray(problem.residuals(physical.tolist()), dtype=float)
            if values.shape != template.shape or not np.all(np.isfinite(values)):
                return np.full_like(template, 1.0e50)
            return values

        # SciPy's pure MINPACK LM cannot enforce bounds.  For that specific
        # request retain its semantics, otherwise use trust-region reflective.
        kwargs = dict(method=self.method, max_nfev=self.max_iterations,
                      ftol=self.tolerance, xtol=self.tolerance, gtol=self.tolerance,
                      diff_step=self.diff_step)
        if self.method != "lm":
            kwargs["bounds"] = (np.zeros_like(lower), np.ones_like(upper))
        result = scipy.least_squares(residuals, normalized_initial, **kwargs)
        position = np.clip(lower + np.asarray(result.x, dtype=float) * scale, lower, upper)
        value = float(problem.log_prob(position.tolist()))
        return LocalResult(
            position.tolist(), value, int(result.nfev), bool(result.success), str(result.message)
        )


class Minuit:
    """MIGRAD/HESSE adapter. Requires the optional :mod:`iminuit` package."""

    def __init__(self, initial, *, max_calls=10000, tolerance=0.1):
        self.initial = initial
        self.max_calls = int(max_calls)
        self.tolerance = float(tolerance)
        if self.max_calls < 1 or self.tolerance <= 0.0:
            raise ValueError("max_calls and tolerance must be positive")

    def maximize(self, problem):
        try:
            from iminuit import Minuit as IMinuit
        except ImportError as exc:
            raise ImportError("Minuit requires iminuit; install moasarc[optimizers]") from exc
        initial, bounds, lower, upper = _initial_and_bounds(problem, self.initial)
        scale = upper - lower
        normalized_initial = (initial - lower) / scale
        objective = _objective(problem, lower, upper)

        def normalized_objective(position):
            return objective(lower + np.asarray(position, dtype=float) * scale)

        names = tuple(getattr(problem, "param_names", ()) or
                      (f"x{index}" for index in range(len(initial))))
        fit = IMinuit(lambda *args: normalized_objective(args), *normalized_initial, name=names)
        fit.errordef = IMinuit.LEAST_SQUARES
        fit.tol = self.tolerance
        for name in names:
            fit.limits[name] = (0.0, 1.0)
        fit.migrad(ncall=self.max_calls)
        position = lower + np.clip(
            np.asarray([fit.values[name] for name in names]), 0.0, 1.0
        ) * scale
        value = float(problem.log_prob(position.tolist()))
        return LocalResult(position.tolist(), value, int(fit.nfcn), bool(fit.fmin.is_valid), str(fit.fmin))


__all__ = [
    "CMAES", "DifferentialEvolution", "LevenbergMarquardt", "LocalResult",
    "Minuit", "NelderMead", "Powell", "Result",
]
