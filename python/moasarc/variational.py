"""Full-rank Gaussian variational approximation in compiled sampler coordinates."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class VariationalTarget(Protocol):
    dimension: int
    coordinate_names: tuple[str, ...]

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


def _fit_gaussian(target, center, initial_covariance, config, *, jax_log_density=None):
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoMultivariateNormal
    from numpyro.infer.initialization import init_to_value
    from scipy.special import ndtri
    from scipy.stats import qmc

    if config.x64:
        jax.config.update("jax_enable_x64", True)
    dimension = target.dimension
    whitening = np.linalg.cholesky(initial_covariance)
    base = dist.Normal(jnp.zeros(dimension), 1.0).to_event(1)
    log_density = target.log_density if jax_log_density is None else jax_log_density

    def model():
        white = numpyro.sample("white", base)
        # The affine Jacobian is constant. Cancel the base site density so
        # the compiled target remains the sole source of priors and Jacobians.
        numpyro.factor("posterior", log_density(center + whitening @ white) - base.log_prob(white))

    guide = AutoMultivariateNormal(
        model, init_loc_fn=init_to_value(values={"white": jnp.zeros(dimension)}),
        init_scale=1.0,
    )

    def rate(step):
        return config.learning_rate / (1 + step / 80) ** 0.65

    svi = SVI(
        model, guide, numpyro.optim.Adam(rate, b1=0.9, b2=0.99),
        Trace_ELBO(num_particles=config.batch_size, vectorize_particles=False),
    )
    state = svi.init(jax.random.PRNGKey(config.seed))
    update = jax.jit(svi.update)
    for step in range(config.num_steps):
        state, loss = update(state)
        if not np.isfinite(float(loss)):
            raise FloatingPointError(f"SVI encountered a nonfinite ELBO at step {step + 1}")
    fitted = guide.get_posterior(svi.get_params(state))
    mean = center + whitening @ np.asarray(fitted.loc)
    lower = np.asarray(fitted.scale_tril)
    fitted_factor = whitening @ lower
    if not np.isfinite(fitted_factor).all() or not np.all(np.diag(lower) > 0):
        raise FloatingPointError("SVI Cholesky factor became nonfinite or singular")

    rng = np.random.default_rng(config.seed)
    draws = mean + rng.normal(size=(config.num_draws, dimension)) @ fitted_factor.T

    def scores(points):
        return np.asarray([float(target.log_density(point)) for point in points])

    logp = scores(draws)
    if not np.all(np.isfinite(logp)):
        raise FloatingPointError("SVI approximation drew nonfinite target positions")
    # Estimate the ELBO gain on independent paired draws in the same chart.
    log_volume = np.log(np.diag(lower)).sum()
    differences = []
    for _ in range(8):
        sobol = qmc.Sobol(dimension, scramble=True, seed=int(rng.integers(2**32)))
        uniform = sobol.random_base2(config.batch_size.bit_length() - 2)
        normal = ndtri(np.clip(uniform, np.finfo(float).eps, 1 - np.finfo(float).eps))
        normal = np.concatenate((normal, -normal))
        final = scores(mean + normal @ fitted_factor.T)
        initial = scores(center + normal @ whitening.T)
        differences.append(float(np.mean(final - initial) + log_volume))
    paired = np.asarray(differences)
    finite = np.isfinite(paired)
    return SVIResult(
        target=target, mean=mean, covariance=fitted_factor @ fitted_factor.T,
        sampler_positions=draws, samples=target.decode_samples(draws), log_density=logp,
        diagnostics={
            "backend": "numpyro",
            "guide": "AutoMultivariateNormal",
            "num_steps": config.num_steps,
            "training_evaluations": config.num_steps * config.batch_size,
            "elbo_improvement": float(paired.mean()) if finite.all() else None,
            "elbo_improvement_se": float(paired.std(ddof=1) / np.sqrt(len(paired))) if finite.all() else None,
            "finite_paired_elbo_batches": int(finite.sum()),
            "coordinate_names": list(target.coordinate_names),
        },
    )
