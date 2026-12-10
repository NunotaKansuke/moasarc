"""NumPyro NUTS execution for compiled moasarc targets."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field, replace
from collections.abc import Mapping
import math
from pathlib import Path
import contextlib
import sys
from typing import Any

import numpy as np

from .parameterization import (
    ParameterizationConfig,
    fit_conditional_parallax,
    galactic_tangent_basis,
    parallax_is_ring_like,
)
from .target import CompiledTarget


@dataclass(frozen=True)
class FisherMetricConfig:
    """Regularization settings for an initial local Fisher/Hessian metric.

    The generic HMC target does not expose per-observation scores, so the
    reusable metric estimate is the *observed posterior information*

    ``- Hessian(log_density)``

    at the requested sampler position.  This is a local Hessian/Fisher
    approximation, not an expected Fisher estimate.  The eigenspectrum is
    clipped to a positive interval before it is inverted into a covariance
    used as NumPyro's initial metric.

    With ``scale_invariant`` (default) the eigenvalues, floor and ceiling are
    those of the Jacobi-scaled information ``S^-1 I S^-1``
    (``S = sqrt|diag I|``), so rescaling a coordinate does not change which
    directions are regularized.  ``negative_curvature="absolute"`` replaces a
    negative eigenvalue by its magnitude (SoftAbs-like) instead of the floor.
    """

    relative_eigenvalue_floor: float = 1e-6
    absolute_eigenvalue_floor: float = 1e-12
    max_condition_number: float = 1e8
    derivative_method: str = "auto"
    finite_difference_step: float = 1e-4
    scale_invariant: bool = True
    negative_curvature: str = "floor"
    relative_width_step: float = 1e-2

    def __post_init__(self):
        if self.negative_curvature not in {"floor", "absolute"}:
            raise ValueError("negative_curvature must be 'floor' or 'absolute'")
        for name in (
            "relative_eigenvalue_floor",
            "absolute_eigenvalue_floor",
            "max_condition_number",
            "finite_difference_step",
        ):
            value = float(getattr(self, name))
            object.__setattr__(self, name, value)
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name == "max_condition_number":
                if value < 1.0:
                    raise ValueError("max_condition_number must be at least 1")
            elif value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.absolute_eigenvalue_floor <= 0.0:
            raise ValueError("absolute_eigenvalue_floor must be positive")
        if self.derivative_method not in {"auto", "autodiff", "finite_difference"}:
            raise ValueError(
                "derivative_method must be 'auto', 'autodiff', or "
                "'finite_difference'"
            )
        if self.finite_difference_step <= 0.0:
            raise ValueError("finite_difference_step must be positive")
        if not (np.isfinite(self.relative_width_step) and self.relative_width_step > 0.0):
            raise ValueError("relative_width_step must be positive and finite")


def _readonly_float_array(value, *, ndim=None):
    array = np.array(np.asarray(value, dtype=float), copy=True)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"expected an array with ndim={ndim}, got {array.ndim}")
    if not np.all(np.isfinite(array)):
        raise ValueError("metric arrays must contain only finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class FisherCovariance:
    """Regularized local covariance estimated from a compiled HMC target.

    ``covariance`` is the inverse of the regularized observed information.
    For NumPyro's flat-vector API this covariance is passed through the
    existing ``inverse_mass_matrix`` argument, matching the representation
    produced by NumPyro's warmup covariance adaptation.  Use
    :meth:`as_inverse_mass_matrix` to select a dense or diagonal form.
    """

    coordinate_names: tuple[str, ...]
    position: np.ndarray
    log_density_hessian: np.ndarray
    observed_information: np.ndarray
    precision: np.ndarray
    covariance: np.ndarray
    raw_eigenvalues: np.ndarray
    regularized_eigenvalues: np.ndarray
    eigenvalue_floor: float
    eigenvalue_ceiling: float
    clipped_eigenvalue_count: int
    method: str = "negative_log_density_hessian"
    derivative_step: float | None = None
    used_derivative_steps: np.ndarray | None = None
    fallback_reason: str | None = None

    def __post_init__(self):
        names = tuple(str(name) for name in self.coordinate_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("coordinate_names must be non-empty and unique")
        object.__setattr__(self, "coordinate_names", names)
        position = _readonly_float_array(self.position, ndim=1)
        object.__setattr__(self, "position", position)
        dimension = len(names)
        for field_name in (
            "log_density_hessian",
            "observed_information",
            "precision",
            "covariance",
        ):
            matrix = _readonly_float_array(getattr(self, field_name), ndim=2)
            if matrix.shape != (dimension, dimension):
                raise ValueError(
                    f"{field_name} shape {matrix.shape} does not match "
                    f"target dimension {dimension}"
                )
            if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-10):
                raise ValueError(f"{field_name} must be symmetric")
            object.__setattr__(self, field_name, matrix)
        for field_name in ("raw_eigenvalues", "regularized_eigenvalues"):
            values = _readonly_float_array(getattr(self, field_name), ndim=1)
            if values.shape != (dimension,):
                raise ValueError(
                    f"{field_name} shape {values.shape} does not match "
                    f"target dimension {dimension}"
                )
            object.__setattr__(self, field_name, values)
        for field_name in ("eigenvalue_floor", "eigenvalue_ceiling"):
            value = float(getattr(self, field_name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field_name} must be positive and finite")
            object.__setattr__(self, field_name, value)
        count = int(self.clipped_eigenvalue_count)
        if count < 0 or count > dimension:
            raise ValueError("clipped_eigenvalue_count is outside its valid range")
        object.__setattr__(self, "clipped_eigenvalue_count", count)
        if self.derivative_step is not None:
            step = float(self.derivative_step)
            if not np.isfinite(step) or step <= 0.0:
                raise ValueError("derivative_step must be positive and finite")
            object.__setattr__(self, "derivative_step", step)
        if self.used_derivative_steps is not None:
            steps = _readonly_float_array(self.used_derivative_steps, ndim=1)
            if steps.shape != (dimension,) or np.any(steps <= 0.0):
                raise ValueError(
                    "used_derivative_steps must be positive with one entry "
                    "per coordinate"
                )
            object.__setattr__(self, "used_derivative_steps", steps)

    @property
    def dimension(self):
        return len(self.coordinate_names)

    @property
    def coordinate_stds(self):
        """Marginal local standard deviations in sampler coordinates."""

        return np.sqrt(np.diag(self.covariance))

    def as_inverse_mass_matrix(self, *, dense_mass: bool) -> np.ndarray:
        """Return the covariance representation accepted by :class:`NUTS`.

        NumPyro calls this input ``inverse_mass_matrix`` even though its
        warmup covariance estimator stores the position covariance in the
        same slot.  A dense run receives the full covariance.  A diagonal run
        receives the reciprocal of the diagonal precision, which is the
        diagonal Fisher approximation rather than the diagonal of a dense
        inverse.
        """

        if dense_mass:
            result = np.array(self.covariance, copy=True)
        else:
            result = np.reciprocal(np.diag(self.precision))
        result.setflags(write=False)
        return result

    def metadata(self):
        """Return compact JSON-compatible provenance for this estimate."""

        result = {
            "method": self.method,
            "coordinate_names": list(self.coordinate_names),
            "position": self.position.tolist(),
            "raw_eigenvalues": self.raw_eigenvalues.tolist(),
            "regularized_eigenvalues": self.regularized_eigenvalues.tolist(),
            "eigenvalue_floor": float(self.eigenvalue_floor),
            "eigenvalue_ceiling": float(self.eigenvalue_ceiling),
            "clipped_eigenvalue_count": int(self.clipped_eigenvalue_count),
            "coordinate_stds": self.coordinate_stds.tolist(),
        }
        if self.derivative_step is not None:
            result["derivative_step"] = float(self.derivative_step)
        if self.used_derivative_steps is not None:
            result["used_derivative_steps"] = self.used_derivative_steps.tolist()
        if self.fallback_reason is not None:
            result["fallback_reason"] = str(self.fallback_reason)
        return result


def _second_derivative_is_unsupported(error):
    message = str(error).lower()
    return any(
        marker in message
        for marker in (
            "cannot be differentiated",
            "custom_jvp",
            "custom_vjp",
            "second derivative",
        )
    )


def _finite_difference_gradient_hessian(target, point, step, absolute_steps=None):
    """Estimate a Hessian from the target's supported first derivative.

    ``step`` is relative to ``max(1, |x|)``; ``absolute_steps`` (one per
    coordinate) overrides it, e.g. a fraction of each local posterior width.
    """

    baseline_value, baseline_gradient = target.value_and_grad(point)
    baseline_value = float(np.asarray(baseline_value))
    baseline_gradient = np.asarray(baseline_gradient, dtype=float)
    if not np.isfinite(baseline_value) or not np.all(np.isfinite(baseline_gradient)):
        raise ValueError("target value and gradient are non-finite at the start")
    dimension = target.dimension
    hessian = np.empty((dimension, dimension), dtype=float)
    used_steps = np.empty(dimension, dtype=float)
    for column in range(dimension):
        base_step = (
            float(step) * max(1.0, abs(float(point[column])))
            if absolute_steps is None
            else float(absolute_steps[column])
        )
        selected = None
        for reduction in range(9):
            current_step = base_step * (0.5 ** reduction)
            plus = np.array(point, copy=True)
            minus = np.array(point, copy=True)
            plus[column] += current_step
            minus[column] -= current_step
            plus_value, plus_gradient = target.value_and_grad(plus)
            minus_value, minus_gradient = target.value_and_grad(minus)
            plus_value = float(np.asarray(plus_value))
            minus_value = float(np.asarray(minus_value))
            plus_gradient = np.asarray(plus_gradient, dtype=float)
            minus_gradient = np.asarray(minus_gradient, dtype=float)
            if (
                np.isfinite(plus_value)
                and np.isfinite(minus_value)
                and np.all(np.isfinite(plus_gradient))
                and np.all(np.isfinite(minus_gradient))
            ):
                selected = (current_step, plus_gradient, minus_gradient)
                break
        if selected is None:
            name = target.coordinate_names[column]
            raise ValueError(
                "finite-difference Fisher estimate could not find a finite "
                f"central stencil for coordinate {name!r}"
            )
        current_step, plus_gradient, minus_gradient = selected
        hessian[:, column] = (plus_gradient - minus_gradient) / (2.0 * current_step)
        used_steps[column] = current_step
    # Central differences should already be symmetric up to numerical noise;
    # use the symmetric observed-information representative consistently with
    # the autodiff path.
    return 0.5 * (hessian + hessian.T), used_steps


def _scaled_finite_difference_hessian(target, point, config):
    """FD Hessian whose steps are a fixed fraction of each local width.

    A step relative to ``max(1, |x|)`` is meaningless for coordinates whose
    posterior width is far below one (``u0`` ~1e-5, an epoch ``t0`` ~1e4
    with width ~1e-3): the stencil would span many widths.  With
    ``scale_invariant`` a first pass gives ``|H_ii|`` and the second pass uses
    ``relative_width_step / sqrt|H_ii|`` per coordinate.
    """

    hessian, steps = _finite_difference_gradient_hessian(
        target, point, config.finite_difference_step
    )
    if not config.scale_invariant:
        return hessian, steps
    curvature = np.abs(np.diag(0.5 * (hessian + hessian.T)))
    widths = np.reciprocal(np.sqrt(np.maximum(curvature, config.absolute_eigenvalue_floor)))
    # Never step further than the first pass did.
    absolute = np.minimum(config.relative_width_step * widths, steps)
    return _finite_difference_gradient_hessian(
        target, point, config.finite_difference_step, absolute_steps=absolute
    )


def estimate_fisher_covariance(
    target: CompiledTarget,
    *,
    position: np.ndarray | None = None,
    config: FisherMetricConfig | None = None,
) -> FisherCovariance:
    """Estimate a regularized local covariance for a compiled target.

    The estimate is formed in the target's sampler coordinates at ``position``
    (or at ``target.initial_position`` when omitted).  ``derivative_method``
    selects exact JAX second derivatives, central finite differences of the
    target's supported first derivative, or an automatic choice.  The latter
    falls back to finite differences when a backend (for example a VBM FFI
    primitive) has no second-order differentiation rule.  The result is then
    symmetrized and spectrally regularized.  This is an observed
    posterior-information approximation; it includes the target's declared
    prior and sampler-coordinate Jacobian because those are part of
    ``target.log_density``.

    The returned object can be supplied to ``NUTSConfig`` explicitly through
    ``estimate.as_inverse_mass_matrix(dense_mass=...)`` or used automatically
    with ``NUTSConfig(fisher_metric=...)``.
    """

    if not isinstance(target, CompiledTarget):
        raise TypeError("target must be a compiled moasarc.CompiledTarget")
    if config is None:
        config = FisherMetricConfig()
    elif not isinstance(config, FisherMetricConfig):
        raise TypeError("config must be FisherMetricConfig")

    if position is None:
        point = np.asarray(target.initial_position, dtype=float)
    else:
        point = np.asarray(position, dtype=float)
    if point.shape != (target.dimension,):
        raise ValueError(
            f"position has shape {point.shape}; expected ({target.dimension},)"
        )
    if not np.all(np.isfinite(point)):
        raise ValueError("position must contain only finite values")
    check = target.check_gradients(point)
    if not check.finite:
        raise ValueError(
            "cannot estimate a Fisher metric at a non-finite target position: "
            f"log_density={check.log_density}"
        )

    import jax

    fallback_reason = None
    derivative_step = None
    used_steps = None
    method = "autodiff_observed_hessian"
    if config.derivative_method == "finite_difference":
        hessian, used_steps = _scaled_finite_difference_hessian(target, point, config)
        derivative_step = config.finite_difference_step
        method = "finite_difference_gradient_hessian"
    else:
        try:
            # Forward-over-reverse gives the full Hessian while preserving the
            # exact target graph.  This is a one-time initialization
            # calculation; the NUTS callback path remains unchanged for
            # production leapfrog evaluations.
            hessian_fn = jax.jacfwd(jax.grad(target.log_density))
            hessian = np.asarray(
                jax.device_get(hessian_fn(point)),
                dtype=float,
            )
        except Exception as error:
            if (
                config.derivative_method == "autodiff"
                or not _second_derivative_is_unsupported(error)
            ):
                raise
            fallback_reason = f"{type(error).__name__}: {error}"
            hessian, used_steps = _scaled_finite_difference_hessian(
                target, point, config
            )
            derivative_step = config.finite_difference_step
            method = "finite_difference_gradient_hessian"
    if hessian.shape != (target.dimension, target.dimension):
        raise RuntimeError(
            "target Hessian has unexpected shape: "
            f"{hessian.shape} != ({target.dimension}, {target.dimension})"
        )
    if not np.all(np.isfinite(hessian)):
        raise ValueError("target Hessian is non-finite at the requested position")
    hessian = 0.5 * (hessian + hessian.T)
    observed_information = -hessian
    # Regularize the spectrum of the Jacobi-scaled information
    # S^-1 I S^-1 with S = sqrt|diag I|.  In raw sampler coordinates a
    # relative eigenvalue floor is not scale invariant: one stiff coordinate
    # (posterior width 1e-5, information 1e10) would lift the floor above the
    # information of every O(1) direction and squash them all.
    if config.scale_invariant:
        diagonal = np.abs(np.diag(observed_information))
        scale = np.sqrt(np.maximum(diagonal, config.absolute_eigenvalue_floor))
    else:
        scale = np.ones(target.dimension)
    scaled = observed_information / np.outer(scale, scale)
    raw_eigenvalues, eigenvectors = np.linalg.eigh(scaled)
    if config.negative_curvature == "absolute":
        # SoftAbs-style: a negative-curvature direction keeps its own scale.
        working = np.abs(raw_eigenvalues)
    else:
        working = raw_eigenvalues
    spectral_scale = max(
        float(np.max(np.abs(raw_eigenvalues))),
        config.absolute_eigenvalue_floor,
    )
    floor = max(
        config.absolute_eigenvalue_floor,
        config.relative_eigenvalue_floor * spectral_scale,
    )
    ceiling = max(floor, floor * config.max_condition_number)
    regularized_eigenvalues = np.clip(working, floor, ceiling)
    clipped = int(np.count_nonzero(
        (raw_eigenvalues < floor) | (raw_eigenvalues > ceiling)
    ))
    precision = (eigenvectors * regularized_eigenvalues) @ eigenvectors.T
    covariance = (eigenvectors * np.reciprocal(regularized_eigenvalues)) @ eigenvectors.T
    precision = precision * np.outer(scale, scale)
    covariance = covariance / np.outer(scale, scale)
    precision = 0.5 * (precision + precision.T)
    covariance = 0.5 * (covariance + covariance.T)
    return FisherCovariance(
        coordinate_names=tuple(target.coordinate_names),
        position=point,
        log_density_hessian=hessian,
        observed_information=observed_information,
        precision=precision,
        covariance=covariance,
        raw_eigenvalues=raw_eigenvalues,
        regularized_eigenvalues=regularized_eigenvalues,
        eigenvalue_floor=floor,
        eigenvalue_ceiling=ceiling,
        clipped_eigenvalue_count=clipped,
        method=method,
        derivative_step=derivative_step,
        used_derivative_steps=(used_steps if derivative_step is not None else None),
        fallback_reason=fallback_reason,
    )


@dataclass(frozen=True)
class AffinePreconditioner:
    """Linear sampler chart ``z = centre + lower @ w`` handed to NumPyro.

    NumPyro's warmup shrinks every estimated metric toward an *absolute*
    ``1e-3`` (``var * n/(n+5) + 1e-3 * 5/(n+5)``).  That is harmless for O(1)
    coordinates but swamps coordinates whose posterior width is ~1e-4
    (``u0``, ``t0``, baseline fluxes): their metric is inflated by orders of
    magnitude and the stiffest direction then sets a tiny step size.  Running
    NumPyro in ``w``, where the initial metric is the identity, makes the same
    shrinkage relative to each direction's own scale.  The Jacobian of the
    affine map is constant, so the target density is unchanged.

    ``lower`` is either a vector (diagonal chart) or a lower-triangular
    Cholesky factor of the initial inverse mass matrix.
    """

    centre: np.ndarray
    lower: np.ndarray

    def __post_init__(self):
        centre = _readonly_float_array(self.centre, ndim=1)
        lower = np.array(np.asarray(self.lower, dtype=float), copy=True)
        if lower.ndim == 1:
            if lower.shape != centre.shape or np.any(lower <= 0.0):
                raise ValueError("diagonal preconditioner must be positive and match centre")
        elif lower.shape != (centre.size, centre.size) or np.any(np.diag(lower) <= 0.0):
            raise ValueError("dense preconditioner must be a lower Cholesky factor")
        if not (np.all(np.isfinite(centre)) and np.all(np.isfinite(lower))):
            raise ValueError("preconditioner must be finite")
        lower.setflags(write=False)
        object.__setattr__(self, "centre", centre)
        object.__setattr__(self, "lower", lower)

    @classmethod
    def from_inverse_mass_matrix(cls, centre, inverse_mass_matrix):
        matrix = np.asarray(inverse_mass_matrix, dtype=float)
        lower = np.sqrt(matrix) if matrix.ndim == 1 else np.linalg.cholesky(matrix)
        return cls(centre=centre, lower=lower)

    @property
    def dense(self):
        return self.lower.ndim == 2

    def to_z(self, w):
        """Sampler coordinates from preconditioned ones (any leading shape)."""

        w = np.asarray(w, dtype=float)
        return self.centre + (w @ self.lower.T if self.dense else w * self.lower)

    def to_w(self, z):
        offset = np.asarray(z, dtype=float) - self.centre
        if not self.dense:
            return offset / self.lower
        from scipy.linalg import solve_triangular

        flat = offset.reshape(-1, self.centre.size)
        return solve_triangular(self.lower, flat.T, lower=True).T.reshape(offset.shape)

    def potential(self, potential_fn):
        import jax.numpy as jnp

        centre = jnp.asarray(self.centre)
        lower = jnp.asarray(self.lower)
        dense = self.dense

        def preconditioned(w):
            return potential_fn(centre + (lower @ w if dense else lower * w))

        return preconditioned

    def inverse_mass_in_z(self, inverse_mass_w):
        """Map a metric adapted in ``w`` back to the sampler chart."""

        m = np.asarray(inverse_mass_w, dtype=float)
        L = self.lower if self.dense else np.diag(self.lower)
        m = np.diag(m) if m.ndim == 1 else m
        return L @ m @ L.T

    def metadata(self):
        return {
            "centre": np.array(self.centre, copy=True),
            "lower": np.array(self.lower, copy=True),
        }


@dataclass(frozen=True)
class NUTSConfig:
    num_warmup: int = 1000
    num_samples: int = 1000
    num_chains: int = 4
    seed: int = 0
    target_accept: float = 0.9
    step_size: float | None = None
    max_tree_depth: int = 10
    dense_mass: bool = True
    x64: bool = True
    chain_method: str = "sequential"
    potential_evaluation: str = "callback"
    progress_log_path: str | Path | None = None
    iteration_log_path: str | Path | None = None
    iteration_log_every: int = 1
    progress_bar: bool = True
    parameterization: ParameterizationConfig = field(
        default_factory=ParameterizationConfig
    )
    pilot_warmup: int = 250
    pilot_samples: int = 250
    max_retries: int = 1
    divergence_threshold: float = 0.01
    retry_target_accept_step: float = 0.05
    init_param: Mapping[str, float] | None = None
    init_positions: np.ndarray | None = None
    inverse_mass_matrix: np.ndarray | None = None
    fisher_metric: FisherMetricConfig | None = None
    adapt_mass_matrix: bool = True
    multi_step: int | None = None
    multi_step_slow_terms: tuple = ("light_curve_likelihood",)
    precondition: bool = False
    initialization: str = "auto"
    cadence: str = "auto"

    def __post_init__(self):
        if self.cadence not in {"auto", "off"}:
            raise ValueError("cadence must be auto or off")
        if self.initialization not in {"auto", "local", "manual"}:
            raise ValueError("initialization must be auto, local or manual")
        for name in ("num_warmup", "num_samples", "num_chains"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("pilot_warmup", "pilot_samples", "max_retries"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("seed", "max_tree_depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} must be an integer")
        if not 0.5 < self.target_accept < 1.0:
            raise ValueError("target_accept must be between 0.5 and 1")
        if self.step_size is not None:
            if not np.isfinite(self.step_size) or self.step_size <= 0.0:
                raise ValueError("step_size must be positive and finite when provided")
        if not 1 <= self.max_tree_depth <= 15:
            raise ValueError("max_tree_depth must be between 1 and 15")
        if self.chain_method not in {"sequential", "parallel", "vectorized"}:
            raise ValueError("invalid NumPyro chain_method")
        if self.potential_evaluation not in {"callback", "inline"}:
            raise ValueError(
                "potential_evaluation must be 'callback' or 'inline'"
            )
        if self.progress_log_path is not None:
            try:
                progress_log_path = Path(self.progress_log_path).expanduser()
            except TypeError as error:
                raise TypeError("progress_log_path must be path-like") from error
            object.__setattr__(self, "progress_log_path", progress_log_path)
        if self.iteration_log_path is not None:
            try:
                iteration_log_path = Path(self.iteration_log_path).expanduser()
            except TypeError as error:
                raise TypeError("iteration_log_path must be path-like") from error
            object.__setattr__(self, "iteration_log_path", iteration_log_path)
        if (
            isinstance(self.iteration_log_every, bool)
            or int(self.iteration_log_every) != self.iteration_log_every
            or int(self.iteration_log_every) < 1
        ):
            raise ValueError("iteration_log_every must be a positive integer")
        if self.multi_step is not None and self.multi_step != "auto" and (
            isinstance(self.multi_step, bool)
            or int(self.multi_step) != self.multi_step
            or int(self.multi_step) < 2
        ):
            raise ValueError("multi_step must be an integer >= 2, 'auto' or None")
        if self.precondition:
            if self.fisher_metric is None and self.inverse_mass_matrix is None:
                raise ValueError(
                    "precondition=True needs an initial metric "
                    "(fisher_metric or inverse_mass_matrix)"
                )
            if self.multi_step is not None:
                raise ValueError("precondition=True is not supported with multi_step")
        if not 0.0 <= self.divergence_threshold < 1.0:
            raise ValueError("divergence_threshold must be in [0, 1)")
        if not 0.0 < self.retry_target_accept_step < 0.5:
            raise ValueError("retry_target_accept_step must be in (0, 0.5)")
        if not isinstance(self.adapt_mass_matrix, (bool, np.bool_)):
            raise TypeError("adapt_mass_matrix must be boolean")
        if self.fisher_metric is not None and not isinstance(
            self.fisher_metric, FisherMetricConfig
        ):
            raise TypeError("fisher_metric must be FisherMetricConfig or None")
        if self.inverse_mass_matrix is not None:
            if self.fisher_metric is not None:
                raise ValueError(
                    "provide either inverse_mass_matrix or fisher_metric, not both"
                )
            matrix = np.asarray(self.inverse_mass_matrix, dtype=float)
            if matrix.ndim not in (1, 2):
                raise ValueError("inverse_mass_matrix must be a vector or square matrix")
            if matrix.ndim == 2 and matrix.shape[0] != matrix.shape[1]:
                raise ValueError("inverse_mass_matrix must be square")
            if not np.all(np.isfinite(matrix)):
                raise ValueError("inverse_mass_matrix must contain only finite values")
            if matrix.ndim == 1:
                if np.any(matrix <= 0.0):
                    raise ValueError("diagonal inverse_mass_matrix entries must be positive")
            else:
                if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
                    raise ValueError("dense inverse_mass_matrix must be symmetric")
                try:
                    np.linalg.cholesky(matrix)
                except np.linalg.LinAlgError as error:
                    raise ValueError("dense inverse_mass_matrix must be positive definite") from error
                if not self.dense_mass:
                    raise ValueError(
                        "a dense inverse_mass_matrix requires dense_mass=True"
                    )
            matrix = np.array(matrix, dtype=float, copy=True)
            matrix.setflags(write=False)
            object.__setattr__(self, "inverse_mass_matrix", matrix)
        if not isinstance(self.parameterization, ParameterizationConfig):
            raise TypeError("parameterization must be ParameterizationConfig")
        if self.init_param is None:
            normalized = {}
        elif not isinstance(self.init_param, Mapping):
            raise TypeError("init_param must be a mapping of physical values")
        else:
            normalized = {}
            for raw_name, raw_value in self.init_param.items():
                name = str(raw_name)
                if not name:
                    raise ValueError("init_param names must be non-empty")
                try:
                    value = float(raw_value)
                except (TypeError, ValueError) as error:
                    raise TypeError(
                        f"init_param value for {name!r} must be a scalar number"
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(
                        f"init_param value for {name!r} must be finite"
                    )
                normalized[name] = value
        object.__setattr__(self, "init_param", normalized)
        if self.init_positions is not None:
            if normalized:
                raise ValueError("provide either init_param or init_positions, not both")
            positions = np.asarray(self.init_positions, dtype=float)
            if positions.ndim not in (1, 2):
                raise ValueError("init_positions must be a vector or matrix")
            if not np.all(np.isfinite(positions)):
                raise ValueError("init_positions must contain only finite values")
            positions = np.array(positions, copy=True)
            positions.setflags(write=False)
            object.__setattr__(self, "init_positions", positions)


@dataclass
class HMCAttempt:
    role: str
    target: CompiledTarget
    sampler_positions: np.ndarray
    samples: dict[str, np.ndarray]
    extra_fields: dict[str, np.ndarray]
    target_accept: float
    diagnostics: dict[str, Any]
    mcmc: Any = field(repr=False)
    adaptation: dict[str, Any] = field(default_factory=dict)

    @property
    def divergences(self):
        values = self.extra_fields.get("diverging")
        return int(np.count_nonzero(values)) if values is not None else 0

    @property
    def divergence_fraction(self):
        values = self.extra_fields.get("diverging")
        return float(np.mean(values)) if values is not None and np.size(values) else 0.0


@dataclass
class HMCResult:
    samples: dict[str, np.ndarray]
    sampler_positions: np.ndarray
    extra_fields: dict[str, np.ndarray]
    diagnostics: dict[str, Any]
    parameterization: dict[str, Any]
    attempts: list[HMCAttempt]
    mcmc: Any = field(repr=False)
    # NumPyro freezes these adaptation values after warmup.  Keep them on the
    # result so callers can persist/reuse the exact production metric without
    # reaching into NumPyro's private state object.
    adaptation: dict[str, Any] = field(default_factory=dict)
    initializer: Any = field(default=None, repr=False)

    @property
    def divergences(self):
        values = self.extra_fields.get("diverging")
        return int(np.count_nonzero(values)) if values is not None else 0

    def get_samples(self, *, group_by_chain=True):
        if group_by_chain:
            return self.samples
        return {
            name: values.reshape((-1,) + values.shape[2:])
            for name, values in self.samples.items()
        }


class _IterationLogger:
    """Per-iteration NUTS diagnostics: physical parameters, step size, accept.

    NumPyro calls the kernel's ``get_diagnostics_str`` once per iteration when
    its progress bar is on.  The logger rides on that hook, so it needs no
    extra potential evaluations; it only decodes the current position.
    """

    SUMMARY_EVERY = 25

    def __init__(self, path, target, max_tree_depth, every=1, to_z=None):
        self.to_z = to_z
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.target = target
        self.max_steps = 2 ** int(max_tree_depth) - 1
        self.every = int(every)
        self.names = tuple(target.output_names)
        self.calls = 0
        self.window = []
        self.divergences = 0
        self._header_written = False

    def _write(self, text):
        # A full disk must not kill a long run; the log is only diagnostics.
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except OSError as error:
            if not getattr(self, "_write_failed", False):
                self._write_failed = True
                print(f"[moasarc] iteration log write failed: {error}", file=sys.stderr, flush=True)

    def __call__(self, state):
        self.calls += 1
        steps = int(state.num_steps)
        diverging = bool(state.diverging)
        saturated = steps >= self.max_steps
        self.divergences += int(diverging)
        self.window.append((saturated, diverging, float(state.accept_prob)))
        iteration = int(state.i)
        if not self._header_written:
            self._write(
                "# it steps depth sat div eps accept mean_accept potential | "
                + " ".join(self.names)
            )
            self._header_written = True
        if iteration % self.every == 0:
            z = np.asarray(state.z)
            decoded = self.target.decode(z if self.to_z is None else self.to_z(z))
            values = []
            for name in self.names:
                value = np.asarray(decoded[name])
                values.append(
                    f"{name}={float(value):.10g}" if value.ndim == 0
                    else f"{name}=[array{value.shape}]"
                )
            depth = int(round(np.log2(steps + 1)))
            potential = -state.exact_logp if hasattr(state, "exact_logp") else state.potential_energy
            self._write(
                f"it={iteration} steps={steps} depth={depth} "
                f"sat={int(saturated)} div={int(diverging)} "
                f"eps={float(state.adapt_state.step_size):.4e} "
                f"accept={float(state.accept_prob):.3f} "
                f"mean_accept={float(state.mean_accept_prob):.3f} "
                f"U={float(potential):.6f} | " + " ".join(values)
            )
        if len(self.window) >= self.SUMMARY_EVERY:
            saturated_fraction = np.mean([item[0] for item in self.window])
            mean_accept = np.mean([item[2] for item in self.window])
            self._write(
                f"# SUMMARY it<={iteration} last{len(self.window)}: "
                f"saturated={saturated_fraction:.2f} "
                f"mean_accept={mean_accept:.3f} "
                f"divergences_total={self.divergences}"
            )
            self.window = []


@contextlib.contextmanager
def _multi_step_integrator(target, substeps, slow_terms):
    """Temporarily swap NumPyro's leapfrog for a nested (RESPA) leapfrog.

    The force is split exactly as ``-grad U = -grad U_slow - grad U_fast``.
    ``U_slow`` (the photometric likelihood: expensive and smooth) is applied
    once per outer step; ``U_fast`` (priors, chart Jacobian, Galactic flow:
    cheap but stiff) is integrated with ``substeps`` inner leapfrog steps.
    The map is symplectic and reversible and the Hamiltonian is the true one,
    so NUTS targets the identical posterior; only the discretization changes.
    """

    if substeps is None:
        yield
        return
    import jax
    import jax.numpy as jnp
    import numpyro.infer.hmc as numpyro_hmc
    from numpyro.infer.hmc_util import IntegratorState, _kinetic_grad

    fast_potential = target.build_fast_potential(slow_terms)
    fast_grad = jax.grad(fast_potential)
    m = int(substeps)

    def velocity_verlet(potential_fn, kinetic_fn, forward_mode_differentiation=False):
        def init_fn(z, r, potential_energy=None, z_grad=None):
            if potential_energy is None or z_grad is None:
                potential_energy, z_grad = jax.value_and_grad(potential_fn)(z)
            return IntegratorState(z, r, potential_energy, z_grad)

        def update_fn(step_size, inverse_mass_matrix, state):
            z, r, _, z_grad = state
            inner = step_size / m
            g_fast = fast_grad(z)
            r = r - 0.5 * step_size * (z_grad - g_fast)

            def body(carry, _):
                z, r, g = carry
                r = r - 0.5 * inner * g
                z = z + inner * _kinetic_grad(kinetic_fn, inverse_mass_matrix, r)
                g = fast_grad(z)
                r = r - 0.5 * inner * g
                return (z, r, g), None

            (z, r, g_fast), _ = jax.lax.scan(body, (z, r, g_fast), None, length=m)
            potential_energy, z_grad = jax.value_and_grad(potential_fn)(z)
            r = r - 0.5 * step_size * (z_grad - g_fast)
            return IntegratorState(z, r, potential_energy, z_grad)

        return init_fn, update_fn

    original = numpyro_hmc.velocity_verlet
    numpyro_hmc.velocity_verlet = velocity_verlet
    try:
        yield
    finally:
        numpyro_hmc.velocity_verlet = original


def _logging_nuts(kernel_class, logger):
    class _LoggingNUTS(kernel_class):
        def get_diagnostics_str(self, state):
            logger(state)
            return super().get_diagnostics_str(state)

    return _LoggingNUTS


class _TeeStream:
    """Write a progress stream to the terminal and a line-flushed log."""

    def __init__(self, stream, log):
        self._stream = stream
        self._log = log

    def write(self, value):
        result = self._stream.write(value)
        self._stream.flush()
        self._log.write(value)
        self._log.flush()
        return len(value) if result is None else result

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def isatty(self):
        return self._stream.isatty()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextmanager
def _progress_log(path):
    if path is None:
        yield
        return
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as log:
        stdout = _TeeStream(sys.stdout, log)
        stderr = _TeeStream(sys.stderr, log)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            yield


def _numpy_tree(value):
    """Copy a NumPyro pytree into ordinary NumPy-backed containers."""

    if isinstance(value, Mapping):
        return {str(key): _numpy_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_numpy_tree(item) for item in value)
    if isinstance(value, list):
        return [_numpy_tree(item) for item in value]
    return np.array(np.asarray(value), copy=True)


def _adaptation_snapshot(mcmc):
    """Return the metric/step size frozen at the end of warmup.

    NumPyro exposes the final HMC state after sampling through ``last_state``;
    its ``adapt_state`` is no longer updated after warmup.  The fallback keeps
    this API usable with older NumPyro releases that do not expose that state.
    """

    state = getattr(mcmc, "last_state", None)
    adapt_state = getattr(state, "adapt_state", None)
    if adapt_state is None:
        return {
            "available": False,
            "source": "numpyro.last_state.adapt_state",
            "reason": "NumPyro did not expose the post-warmup adaptation state",
        }
    step_size = np.asarray(adapt_state.step_size)
    snapshot = {
        "available": True,
        "source": "numpyro.last_state.adapt_state",
        "step_size": (
            float(step_size)
            if step_size.ndim == 0
            else np.array(step_size, copy=True)
        ),
    }
    for name in (
        "inverse_mass_matrix",
        "mass_matrix_sqrt",
        "mass_matrix_sqrt_inv",
    ):
        value = getattr(adapt_state, name, None)
        if value is not None:
            snapshot[name] = _numpy_tree(value)
    inverse = snapshot.get("inverse_mass_matrix")
    if isinstance(inverse, np.ndarray):
        if inverse.ndim == 1:
            snapshot["mass_matrix"] = np.reciprocal(inverse)
        elif inverse.shape[-2] == inverse.shape[-1]:
            snapshot["mass_matrix"] = np.linalg.inv(inverse)
        else:
            snapshot["mass_matrix"] = np.reciprocal(inverse)
    return snapshot


class NUTS:
    """HMC-first runner with built-in pilot parameterization selection."""

    def __init__(self, model_or_target, config: NUTSConfig | None = None, **options):
        if config is not None and options:
            raise TypeError("provide NUTSConfig or keyword options, not both")
        self.subject = model_or_target
        self.config = config or NUTSConfig(**options)
        if self.config.x64:
            import jax

            jax.config.update("jax_enable_x64", True)

    def _compile(self, parameterization, *, conditional=None, initial_values=None):
        if isinstance(self.subject, CompiledTarget):
            if conditional is not None or initial_values is not None:
                raise TypeError("a precompiled target cannot be reparameterized")
            return self.subject
        return self.subject.compile(
            parameterization=parameterization,
            conditional_parallax=conditional,
            initial_values=initial_values,
        )

    def _prepare_run(self, target, initial, chains, pilot_samples=None):
        config = self.config
        explicit_geometry = (
            config.init_positions is not None or config.inverse_mass_matrix is not None
            or config.fisher_metric is not None or config.multi_step is not None
        )
        if explicit_geometry and config.initialization == "local":
            raise ValueError("local initialization conflicts with the supplied sampler geometry")
        use_auto = (
            config.initialization == "auto" and not isinstance(self.subject, CompiledTarget)
            and self.subject.data is not None and bool(config.init_param)
        )
        if explicit_geometry or not (use_auto or config.initialization == "local"):
            return self, initial, None

        from ._initial_geometry import prepare_geometry, widen_from_pilot

        centre, covariance, report = prepare_geometry(target, initial)
        if covariance is None:
            return self, centre, report
        if pilot_samples is not None:
            covariance, report["pilot_geometry"] = widen_from_pilot(target, covariance, pilot_samples)
        metric = covariance if config.dense_mass else np.diag(covariance)
        runner = NUTS(target, replace(config, inverse_mass_matrix=metric,
                                      precondition=True, initialization="manual"))
        # Disperse chains in units of posterior width, including very narrow
        # epoch/flux directions. All chains start at finite checked positions.
        starts = np.broadcast_to(centre, (chains, centre.size)).copy()
        rng = np.random.default_rng(config.seed)
        lower = np.linalg.cholesky(covariance)
        for row in starts[1:]:
            offset = lower @ rng.standard_normal(centre.size)
            for fraction in (0.25, 0.0625, 0.015625):
                proposal = centre + fraction * offset
                if target.check_gradients(proposal).finite:
                    row[:] = proposal
                    break
        return runner, starts, report

    @staticmethod
    def _chain_initial_positions(initial, chains):
        initial = np.asarray(initial, dtype=float)
        if initial.ndim == 2:
            if initial.shape[0] != chains:
                raise ValueError(
                    "init_positions must contain exactly one row per chain: "
                    f"{initial.shape[0]} != {chains}"
                )
            if chains == 1:
                return np.array(initial[0], copy=True)
            return np.array(initial, copy=True)
        if initial.ndim != 1:
            raise ValueError("initial sampler position must be a vector or matrix")
        if chains == 1:
            return initial
        offsets = np.linspace(-0.5, 0.5, chains, dtype=float)[:, None] * 1e-3
        signs = np.where(np.arange(initial.size)[None, :] % 2, -1.0, 1.0)
        return np.broadcast_to(initial, (chains, initial.size)).copy() + offsets * signs

    def _run_once(
        self,
        target,
        *,
        role,
        warmup,
        samples,
        chains,
        seed,
        target_accept,
        initial=None,
        progress_bar=None,
    ):
        import jax
        from numpyro.infer import MCMC, NUTS as NumPyroNUTS

        requested = target.initial_position if initial is None else np.asarray(initial)
        initial = self._chain_initial_positions(requested, chains)
        check_positions = initial[None, :] if initial.ndim == 1 else initial
        for chain, check_position in enumerate(check_positions):
            check = target.check_gradients(check_position)
            if not check.finite:
                raise RuntimeError(
                    "initial HMC target or gradient is non-finite for chain "
                    f"{chain}; log_density={check.log_density}, "
                    f"gradient={check.gradient}"
                )
        check_position = check_positions[0]
        initial_metric = None
        if self.config.fisher_metric is not None:
            estimate = estimate_fisher_covariance(
                target,
                position=check_position,
                config=self.config.fisher_metric,
            )
            inverse_mass_matrix = estimate.as_inverse_mass_matrix(
                dense_mass=self.config.dense_mass
            )
            initial_metric = estimate.metadata()
            initial_metric["dense_mass"] = bool(self.config.dense_mass)
            initial_metric["inverse_mass_matrix"] = np.array(
                inverse_mass_matrix, copy=True
            )
        else:
            inverse_mass_matrix = self.config.inverse_mass_matrix
            if inverse_mass_matrix is not None:
                initial_metric = {
                    "method": "NUTSConfig.inverse_mass_matrix",
                    "coordinate_names": list(target.coordinate_names),
                    "dense_mass": bool(self.config.dense_mass),
                    "inverse_mass_matrix": np.array(
                        inverse_mass_matrix, copy=True
                    ),
                }
        if inverse_mass_matrix is not None:
            if inverse_mass_matrix.ndim == 1:
                if inverse_mass_matrix.shape != (target.dimension,):
                    raise ValueError(
                        "inverse_mass_matrix dimension does not match the compiled "
                        f"target: {inverse_mass_matrix.shape} != ({target.dimension},)"
                    )
            elif inverse_mass_matrix.shape != (target.dimension, target.dimension):
                raise ValueError(
                    "inverse_mass_matrix shape does not match the compiled target: "
                    f"{inverse_mass_matrix.shape} != "
                    f"({target.dimension}, {target.dimension})"
                )
        cadence = None
        cadence_report = {"mode": "full", "reason": "disabled"}
        if self.config.cadence == "auto" and self.config.multi_step is None:
            from .cadence import auto_cadence
            cadence, cadence_report = auto_cadence(target, check_positions, inverse_mass_matrix, seed)
        elif self.config.multi_step is not None:
            cadence_report["reason"] = "multi-step integrator"
        if cadence is None:
            potential_fn = target.potential_fn
            if self.config.potential_evaluation == "callback":
                target.prepare_callback_evaluator(check_position)
                potential_fn = target.callback_potential_fn
        elif self.config.potential_evaluation == "callback":
            evaluator = cadence.value_and_grad.lower(check_position).compile()
            potential_fn = target._build_callback_potential(evaluator)
        else:
            def potential_fn(z):
                return -cadence.log_density(z)
        preconditioner = None
        kernel_inverse_mass = inverse_mass_matrix
        if self.config.precondition:
            # A Fisher estimate always whitens with its full covariance: the
            # correlations (e.g. tE-u0) then live in the chart, and NumPyro's
            # diagonal or dense adaptation only refines an O(1) metric.
            preconditioner = AffinePreconditioner.from_inverse_mass_matrix(
                check_position,
                estimate.covariance
                if self.config.fisher_metric is not None
                else inverse_mass_matrix,
            )
            potential_fn = preconditioner.potential(potential_fn)
            initial = preconditioner.to_w(initial)
            kernel_inverse_mass = None  # identity in the preconditioned chart
        kernel_class = NumPyroNUTS
        extra_fields = ("diverging", "num_steps", "accept_prob")
        if cadence is not None:
            from .cadence import corrected_nuts
            exact = target.log_density
            if preconditioner is not None:
                exact = preconditioner.potential(exact)
            kernel_class = corrected_nuts(kernel_class, exact)
            extra_fields += ("exact_logp", "correction_prob", "correction_accepted")
        if self.config.iteration_log_path is not None:
            kernel_class = _logging_nuts(
                kernel_class,
                _IterationLogger(
                    self.config.iteration_log_path,
                    target,
                    self.config.max_tree_depth,
                    every=self.config.iteration_log_every,
                    to_z=None if preconditioner is None else preconditioner.to_z,
                ),
            )
        kernel = kernel_class(
            potential_fn=potential_fn,
            target_accept_prob=float(target_accept),
            max_tree_depth=self.config.max_tree_depth,
            dense_mass=self.config.dense_mass,
            inverse_mass_matrix=kernel_inverse_mass,
            adapt_mass_matrix=self.config.adapt_mass_matrix,
            **({} if self.config.step_size is None else {"step_size": self.config.step_size}),
        )
        show_progress = self.config.progress_bar if progress_bar is None else progress_bar
        mcmc = MCMC(
            kernel,
            num_warmup=int(warmup),
            num_samples=int(samples),
            num_chains=int(chains),
            chain_method=self.config.chain_method,
            progress_bar=show_progress,
        )
        if self.config.iteration_log_path is not None and show_progress:
            # numpyro turns the progress bar off when CI is set, which also
            # skips the per-iteration hook the iteration log is written from.
            mcmc.progress_bar = True
        with _progress_log(self.config.progress_log_path):
            print(
                f"[moasarc] role={role} chains={chains} warmup={warmup} "
                f"samples={samples} seed={seed} cadence={cadence_report}",
                file=sys.stderr,
                flush=True,
            )
            substeps = self.config.multi_step
            slow_terms = self.config.multi_step_slow_terms
            plan = None
            if substeps == "auto":
                from .multistep import plan_multi_step

                plan = plan_multi_step(
                    target,
                    inverse_mass_matrix,
                    position=check_position,
                )
                print(
                    f"[moasarc] multi-step plan: substeps={plan.substeps} "
                    f"slow={list(plan.slow_terms)} "
                    f"reference_step={plan.step_reference:.3g}",
                    file=sys.stderr,
                    flush=True,
                )
                substeps = plan.substeps if plan.substeps > 1 else None
                slow_terms = plan.slow_terms
            with _multi_step_integrator(target, substeps, slow_terms):
                mcmc.run(
                    jax.random.PRNGKey(int(seed)),
                    init_params=initial,
                    extra_fields=extra_fields,
                )
        positions = np.asarray(mcmc.get_samples(group_by_chain=True))
        if preconditioner is not None:
            positions = preconditioner.to_z(positions)
        physical = target.decode_samples(positions)
        extra = {
            name: np.asarray(value)
            for name, value in mcmc.get_extra_fields(group_by_chain=True).items()
        }
        adaptation = _adaptation_snapshot(mcmc)
        if preconditioner is not None and adaptation.get("available"):
            # Keep the snapshot in the sampler chart so it can seed later runs;
            # the chart-w metric is recorded beside the preconditioner.
            inverse_w = adaptation["inverse_mass_matrix"]
            adaptation["preconditioner"] = preconditioner.metadata()
            adaptation["preconditioner"]["inverse_mass_matrix"] = inverse_w
            if chains > 1:
                inverse_z = np.stack([preconditioner.inverse_mass_in_z(m) for m in inverse_w])
            else:
                inverse_z = preconditioner.inverse_mass_in_z(inverse_w)
            adaptation["inverse_mass_matrix"] = inverse_z
            adaptation["mass_matrix"] = np.linalg.inv(inverse_z)
            for name in ("mass_matrix_sqrt", "mass_matrix_sqrt_inv"):
                adaptation.pop(name, None)
        if initial_metric is not None:
            adaptation["initial_metric"] = initial_metric
        if plan is not None:
            adaptation["multi_step_plan"] = plan.metadata()
        diagnostics = _diagnostics(physical, extra)
        if cadence is not None:
            cadence_report["correction_acceptance"] = float(np.mean(extra["correction_accepted"]))
            cadence_report["mean_correction_probability"] = float(np.mean(extra["correction_prob"]))
        diagnostics["cadence"] = cadence_report
        diagnostics["potential_evaluation"] = self.config.potential_evaluation
        diagnostics["max_depth_fraction"] = float(np.mean(
            extra["num_steps"] >= 2 ** self.config.max_tree_depth - 1
        ))
        return HMCAttempt(
            role=role,
            target=target,
            sampler_positions=positions,
            samples=physical,
            extra_fields=extra,
            target_accept=float(target_accept),
            diagnostics=diagnostics,
            mcmc=mcmc,
            adaptation=adaptation,
        )

    def run(self):
        config = self.config
        parameterization = config.parameterization
        attempts = []
        conditional = None
        requested_initial = dict(config.init_param)

        is_precompiled = isinstance(self.subject, CompiledTarget)
        if (not is_precompiled and self.subject._parallax_amplitude_bounds is not None
                and parameterization.parallax == "auto"):
            lower, _ = self.subject._parallax_amplitude_bounds
            parameterization = replace(parameterization, parallax="gaussian_radial" if lower == 0 else "radial_square")
        if config.init_positions is not None and not is_precompiled:
            raise TypeError(
                "init_positions are sampler coordinates and require a "
                "precompiled CompiledTarget"
            )
        parameter_names = (
            set(self.subject.physical_names)
            if is_precompiled
            else {parameter.name for parameter in self.subject._parameters}
        )
        unknown_initial = sorted(set(requested_initial) - parameter_names)
        if unknown_initial:
            raise ValueError(
                "init_param refers to unknown model parameters: "
                + ", ".join(unknown_initial)
            )
        event = None if is_precompiled else getattr(self.subject, "event", None)
        sky = getattr(event, "sky", None)
        needs_parallax_pilot = (
            not is_precompiled
            and parameterization.parallax in {"auto", "lb_conditional"}
            and {"piEN", "piEE"}.issubset(parameter_names)
            and sky is not None
            and config.pilot_warmup > 0
            and config.pilot_samples > 0
        )

        if needs_parallax_pilot:
            direct_config = replace(parameterization, parallax="direct")
            pilot_target = self._compile(
                direct_config,
                initial_values=requested_initial or None,
            )
            pilot_runner, pilot_start, pilot_report = self._prepare_run(
                pilot_target, pilot_target.initial_position, 1
            )
            pilot = pilot_runner._run_once(
                pilot_target,
                role="parallax-pilot",
                initial=np.asarray(pilot_start).reshape(-1, pilot_target.dimension)[0],
                warmup=config.pilot_warmup,
                samples=config.pilot_samples,
                chains=1,
                seed=config.seed,
                target_accept=config.target_accept,
                progress_bar=config.progress_bar,
            )
            if pilot_report is not None:
                pilot.diagnostics["initialization"] = pilot_report
            attempts.append(pilot)
            use_conditional = parameterization.parallax == "lb_conditional" or parallax_is_ring_like(
                pilot.samples["piEN"], pilot.samples["piEE"]
            )
            if use_conditional:
                basis = galactic_tangent_basis(sky.ra_deg, sky.dec_deg)
                conditional = fit_conditional_parallax(
                    pilot.samples["piEN"],
                    pilot.samples["piEE"],
                    basis_lb_from_ne=basis,
                    harmonics=parameterization.conditional_harmonics,
                )
                production_config = replace(parameterization, parallax="lb_conditional")
            else:
                production_config = replace(parameterization, parallax="direct")
            pilot_initial = {
                name: float(np.median(values))
                for name, values in pilot.samples.items()
                if name in parameter_names and np.asarray(values).ndim == 2
            }
            initial_values = pilot_initial
            if requested_initial:
                # Source/blend fluxes and theta_star depend on the nonlinear
                # physical start.  Recompute those suggestions at an explicit
                # init_param instead of pairing them with pilot medians from a
                # different lens model.  Independent error-scale starts can
                # safely be retained.
                nonlinear_requested = any(
                    not name.startswith(("Fs_", "Fb_", "log_k_"))
                    for name in requested_initial
                )
                if nonlinear_requested:
                    initial_values = {
                        name: value
                        for name, value in initial_values.items()
                        if not name.startswith(("Fs_", "Fb_"))
                        and name != "theta_star"
                    }
                initial_values.update(requested_initial)
        else:
            production_config = parameterization
            if production_config.parallax == "auto":
                production_config = replace(production_config, parallax="direct")
            initial_values = requested_initial or None

        target = self._compile(
            production_config,
            conditional=conditional,
            initial_values=initial_values,
        )
        if config.init_positions is not None:
            expected_tail = (target.dimension,)
            if config.init_positions.shape[-1:] != expected_tail:
                raise ValueError(
                    "init_positions dimension does not match the compiled target: "
                    f"{config.init_positions.shape}"
                )
            initial = config.init_positions
        else:
            initial = (
                target.encode(requested_initial)
                if is_precompiled and requested_initial
                else target.initial_position
            )
        runner, initial, preparation = self._prepare_run(
            target, initial, config.num_chains, pilot.samples if needs_parallax_pilot else None
        )
        production = runner._run_once(
            target,
            role="production",
            warmup=config.num_warmup,
            samples=config.num_samples,
            chains=config.num_chains,
            seed=config.seed + 1,
            target_accept=config.target_accept,
            initial=initial,
        )
        attempts.append(production)

        current = production
        for retry in range(config.max_retries):
            if current.divergence_fraction <= config.divergence_threshold:
                break
            next_accept = min(
                0.99,
                current.target_accept + config.retry_target_accept_step,
            )
            medians = {
                name: float(np.median(values))
                for name, values in current.samples.items()
                if name in target.physical_names and np.asarray(values).ndim == 2
            }
            retry_initial = target.encode(medians)
            current = runner._run_once(
                target,
                role=f"retry-{retry + 1}",
                warmup=config.num_warmup,
                samples=config.num_samples,
                chains=config.num_chains,
                seed=config.seed + 2 + retry,
                target_accept=next_accept,
                initial=retry_initial,
            )
            attempts.append(current)

        selected = min(
            [attempt for attempt in attempts if attempt.role != "parallax-pilot"],
            key=lambda attempt: (attempt.divergence_fraction, -attempt.target_accept),
        )
        if preparation is not None:
            selected.diagnostics["initialization"] = preparation
        return HMCResult(
            samples=selected.samples,
            sampler_positions=selected.sampler_positions,
            extra_fields=selected.extra_fields,
            diagnostics=selected.diagnostics,
            parameterization=selected.target.parameterization_metadata(),
            attempts=attempts,
            mcmc=selected.mcmc,
            adaptation=selected.adaptation,
        )


def _diagnostics(samples, extra_fields):
    from numpyro.diagnostics import summary

    try:
        result = summary(samples, group_by_chain=True)
        normalized = {
            name: {
                key: float(value) if np.ndim(value) == 0 else np.asarray(value)
                for key, value in values.items()
            }
            for name, values in result.items()
        }
    except (AssertionError, ValueError):
        normalized = {}
    diverging = np.asarray(extra_fields.get("diverging", []), dtype=bool)
    num_steps = np.asarray(extra_fields.get("num_steps", []), dtype=float)
    accept_prob = np.asarray(extra_fields.get("accept_prob", []), dtype=float)
    return {
        "parameters": normalized,
        "divergences": int(np.count_nonzero(diverging)),
        "divergence_fraction": float(np.mean(diverging)) if diverging.size else 0.0,
        "mean_num_steps": float(np.mean(num_steps)) if num_steps.size else float("nan"),
        "mean_accept_prob": float(np.mean(accept_prob)) if accept_prob.size else float("nan"),
    }


__all__ = [
    "FisherCovariance",
    "FisherMetricConfig",
    "HMCAttempt",
    "HMCResult",
    "NUTS",
    "NUTSConfig",
    "estimate_fisher_covariance",
]
