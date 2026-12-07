"""Full-rank Gaussian variational approximation in compiled sampler coordinates."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class VariationalTarget(Protocol):
    dimension: int
    coordinate_names: tuple[str, ...]

    def value_and_grad(self, position): ...
    def log_density(self, position): ...
    def decode_samples(self, positions): ...


@dataclass(frozen=True)
class SVIConfig:
    """Settings for first-order, full-rank Gaussian SVI."""

    num_steps: int = 160
    batch_size: int = 8
    num_draws: int = 128
    learning_rate: float = 0.04
    seed: int = 0
    eigenvalue_floor: float = 1e-10
    eigenvalue_ceiling: float = 1e10
    x64: bool = True

    def __post_init__(self):
        for name in ("num_steps", "batch_size", "num_draws", "seed"):
            value = getattr(self, name)
            minimum = 0 if name == "seed" else 1
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))
        if self.batch_size < 2 or self.batch_size & (self.batch_size - 1):
            raise ValueError("batch_size must be a power of two >= 2")
        for name in ("learning_rate", "eigenvalue_floor", "eigenvalue_ceiling"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.eigenvalue_ceiling < self.eigenvalue_floor:
            raise ValueError("eigenvalue_ceiling must be at least eigenvalue_floor")
        if not isinstance(self.x64, (bool, np.bool_)):
            raise TypeError("x64 must be boolean")


@dataclass
class SVIResult:
    """Gaussian approximation and draws in the chart owned by `target`."""

    target: VariationalTarget = field(repr=False)
    mean: np.ndarray
    covariance: np.ndarray
    sampler_positions: np.ndarray
    samples: dict[str, np.ndarray]
    log_density: np.ndarray
    diagnostics: dict

    @property
    def coordinate_names(self):
        return self.target.coordinate_names

    def initial_positions(self, num_chains):
        if not 1 <= num_chains <= len(self.sampler_positions):
            raise ValueError("SVI produced fewer draws than requested NUTS chains")
        positions = self.sampler_positions[:num_chains].copy()
        return positions[0] if num_chains == 1 else positions


def _fit_gaussian(target, center, initial_covariance, config):
    from scipy.special import ndtri
    from scipy.stats import qmc

    rng = np.random.default_rng(config.seed)
    dimension = target.dimension
    whitening = np.linalg.cholesky(initial_covariance)
    mean = np.zeros(dimension)
    factor_params = np.zeros((dimension, dimension))
    first_moment = np.zeros(dimension + dimension**2)
    second_moment = np.zeros_like(first_moment)
    diagonal = np.diag_indices(dimension)
    sobol_power = config.batch_size.bit_length() - 2

    def factor():
        lower = np.tril(factor_params)
        lower[diagonal] = np.exp(factor_params[diagonal])
        if not np.all(np.isfinite(lower)) or np.any(lower[diagonal] == 0):
            raise FloatingPointError("SVI Cholesky factor became nonfinite or singular")
        return lower

    def noise():
        seed = int(rng.integers(2**32))
        uniform = qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(sobol_power)
        normal = ndtri(np.clip(uniform, np.finfo(float).eps, 1 - np.finfo(float).eps))
        return np.concatenate((normal, -normal))

    def positions(white):
        return center + white @ whitening.T

    def log_density(points):
        return np.asarray([float(target.log_density(point)) for point in points])

    for step in range(1, config.num_steps + 1):
        lower = factor()
        normal = noise()
        points = positions(mean + normal @ lower.T)
        evaluations = [target.value_and_grad(point) for point in points]
        values = np.asarray([value for value, _ in evaluations], dtype=float)
        gradients = np.asarray([gradient for _, gradient in evaluations], dtype=float)
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(gradients)):
            raise FloatingPointError(
                f"SVI batch {step} encountered a nonfinite target value or gradient; "
                "check target support and the initial position/covariance"
            )
        # Pathwise ELBO gradient with the zero-mean guide score removed.
        residual = gradients @ whitening + np.linalg.solve(lower.T, normal.T).T
        factor_gradient = np.tril(residual.T @ normal / len(normal))
        factor_gradient[diagonal] *= lower[diagonal]
        gradient = np.r_[residual.mean(axis=0), factor_gradient.ravel()]
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.99 * second_moment + 0.01 * gradient**2
        rate = config.learning_rate / (1 + (step - 1) / 80) ** 0.65
        update = rate * (first_moment / (1 - 0.9**step)) / (
            np.sqrt(second_moment / (1 - 0.99**step)) + 1e-8
        )
        mean += update[:dimension]
        factor_params += update[dimension:].reshape(factor_params.shape)

    lower = factor()
    fitted_factor = whitening @ lower
    draws = positions(mean + rng.normal(size=(config.num_draws, dimension)) @ lower.T)
    logp = log_density(draws)
    if not np.all(np.isfinite(logp)):
        raise FloatingPointError("SVI approximation drew nonfinite target positions")
    # Fresh paired batches compare the learned guide with its starting Gaussian.
    log_volume = np.log(lower[diagonal]).sum()
    differences = []
    for _ in range(8):
        normal = noise()
        fitted = log_density(positions(mean + normal @ lower.T))
        initial = log_density(positions(normal))
        if np.all(np.isfinite(fitted)) and np.all(np.isfinite(initial)):
            differences.append(float(np.mean(fitted - initial) + log_volume))
        else:
            differences.append(np.nan)
    paired = np.asarray(differences)
    valid_elbo = np.all(np.isfinite(paired))
    return SVIResult(
        target=target,
        mean=positions(mean),
        covariance=fitted_factor @ fitted_factor.T,
        sampler_positions=draws,
        samples=target.decode_samples(draws),
        log_density=logp,
        diagnostics={
            "num_steps": config.num_steps,
            "training_evaluations": config.num_steps * config.batch_size,
            "elbo_improvement": float(paired.mean()) if valid_elbo else None,
            "elbo_improvement_se": float(paired.std(ddof=1) / np.sqrt(paired.size)) if valid_elbo else None,
            "finite_paired_elbo_batches": int(np.isfinite(paired).sum()),
            "coordinate_names": list(target.coordinate_names),
        },
    )
