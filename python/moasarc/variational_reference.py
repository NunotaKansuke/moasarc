"""Portable light-curve reference fitted to variational latent samples.

The component is intentionally sampler-independent.  It models a Gaussian SVI
component in the numerically stable coordinates
``(t0, log tE, u0, log rho, log q, log s, alpha, piEN, piEE)`` and adds a
Student-t safety tail in the same space.  The public density is with respect to
the physical light-curve coordinates, including the required log-Jacobian.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


PARAMETER_NAMES = ("t0", "tE", "u0", "rho", "q", "s", "alpha", "piEN", "piEE")
_LOG_2PI = float(np.log(2.0 * np.pi))


def _rows(value, dimension=9):
    array = np.asarray(value, dtype=float)
    single = array.ndim == 1
    if single:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != dimension:
        raise ValueError(f"expected (n, {dimension}) samples")
    return array, single


def _logsumexp(values):
    maximum = np.max(values, axis=0, keepdims=True)
    return np.squeeze(maximum + np.log(np.exp(values - maximum).sum(axis=0, keepdims=True)), axis=0)


class VariationalReference:
    """Gaussian variational component plus broad Student-t tail for ``q_Y``."""

    def __init__(self, mean, factor, *, tail_fraction=0.03, tail_scale=4.0, tail_df=5.0):
        self.mean = np.asarray(mean, dtype=float)
        self.factor = np.asarray(factor, dtype=float)
        self.dimension = len(self.mean)
        self.dim = self.dimension  # LAPS/pocoMC reference-density protocol.
        if self.dimension != 9 or self.factor.shape != (9, 9):
            raise ValueError("VariationalReference is defined for the nine-dimensional light-curve block")
        if not 0.0 < tail_fraction < 1.0 or tail_scale <= 0.0 or tail_df <= 0.0:
            raise ValueError("invalid tail parameters")
        self.tail_fraction = float(tail_fraction)
        self.tail_scale = float(tail_scale)
        self.tail_df = float(tail_df)
        self._log_det = float(np.log(np.diag(self.factor)).sum())

    @classmethod
    def fit(cls, latent_samples, *, weights=None, **kwargs):
        samples, _ = _rows(latent_samples)
        if not np.all(np.isfinite(samples)) or len(samples) < 2:
            raise ValueError("need at least two finite latent samples")
        if weights is None:
            weights = np.full(len(samples), 1.0 / len(samples))
        else:
            weights = np.asarray(weights, dtype=float).reshape(-1)
            if weights.shape != (len(samples),) or np.any(weights < 0.0) or not np.isfinite(weights).all() or weights.sum() <= 0.0:
                raise ValueError("weights must be finite non-negative values matching latent_samples")
            weights = weights / weights.sum()
        mean = weights @ samples
        centered = samples - mean
        # Unbiased weighted covariance (falls back to the population form for
        # a single effective weight, where the tiny diagonal below keeps it PD).
        denom = max(1.0 - np.sum(weights * weights), np.finfo(float).eps)
        covariance = (centered * weights[:, None]).T @ centered / denom
        scale = max(1.0, float(np.max(np.diag(covariance))))
        covariance += np.eye(9) * 1e-12 * scale
        return cls(mean, np.linalg.cholesky(covariance), **kwargs)

    @staticmethod
    def to_latent(y):
        rows, single = _rows(y)
        if np.any(rows[:, (1, 3, 4, 5)] <= 0.0):
            raise ValueError("tE, rho, q, and s must be positive")
        z = rows.copy()
        z[:, (1, 3, 4, 5)] = np.log(z[:, (1, 3, 4, 5)])
        return z[0] if single else z

    @staticmethod
    def to_physical(z):
        rows, single = _rows(z)
        y = rows.copy()
        y[:, (1, 3, 4, 5)] = np.exp(y[:, (1, 3, 4, 5)])
        return y[0] if single else y

    def _mahalanobis(self, z):
        whitened = np.linalg.solve(self.factor, (z - self.mean).T).T
        return np.sum(whitened * whitened, axis=1)

    def sample(self, n, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        n = int(n)
        use_tail = rng.random(n) < self.tail_fraction
        z = self.mean + rng.normal(size=(n, 9)) @ self.factor.T
        n_tail = int(use_tail.sum())
        if n_tail:
            z[use_tail] = self.mean + (
                rng.normal(size=(n_tail, 9)) @ (self.factor * self.tail_scale).T
            ) / np.sqrt(rng.chisquare(self.tail_df, size=n_tail) / self.tail_df)[:, None]
        return self.to_physical(z)

    def log_prob(self, y):
        rows, single = _rows(y)
        valid = np.all(rows[:, (1, 3, 4, 5)] > 0.0, axis=1)
        result = np.full(len(rows), -np.inf)
        if np.any(valid):
            z = self.to_latent(rows[valid])
            mahal = self._mahalanobis(z)
            normal = -0.5 * (9 * _LOG_2PI + mahal) - self._log_det
            tail_log_det = self._log_det + 9 * np.log(self.tail_scale)
            tail_norm = math.lgamma((self.tail_df + 9) / 2) - math.lgamma(self.tail_df / 2) - 4.5 * np.log(self.tail_df * np.pi) - tail_log_det
            tail = tail_norm - 0.5 * (self.tail_df + 9) * np.log1p(mahal / (self.tail_df * self.tail_scale**2))
            latent_density = _logsumexp(np.vstack((np.log1p(-self.tail_fraction) + normal, np.log(self.tail_fraction) + tail)))
            # dz/dy for the four log coordinates.
            result[valid] = latent_density - np.log(rows[valid][:, (1, 3, 4, 5)]).sum(axis=1)
        return float(result[0]) if single else result

    def save(self, path):
        path = Path(path)
        np.savez_compressed(path, mean=self.mean, factor=self.factor, parameter_names=np.asarray(PARAMETER_NAMES))
        path.with_suffix(path.suffix + ".json").write_text(json.dumps({
            "tail_fraction": self.tail_fraction, "tail_scale": self.tail_scale, "tail_df": self.tail_df,
            "coordinate_system": "t0, log(tE), u0, log(rho), log(q), log(s), alpha, piEN, piEE",
        }, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = np.load(path)
        config = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        return cls(data["mean"], data["factor"], **{key: config[key] for key in ("tail_fraction", "tail_scale", "tail_df")})

    def optimizer_space(self, log_indices=(4, 5)):
        """Return a normalized wrapper for optimizers that store ``q,s`` as logs.

        LAPS's current gamma production layout uses precisely this convention.
        Keeping the wrapper separate preserves the public on-disk component as
        a physical-coordinate ``q_Y`` while supplying the correct Jacobian to
        the sampler-facing density.
        """
        return OptimizerSpaceReference(self, log_indices)


class TemperedVariationalMixtureReference:
    """Normalized mixture of independently fitted tempered SVI components.

    Temperatures are deliberately retained as separate components: a single
    Gaussian guide cannot represent both the sharp beta=1 peak and the broad
    directions discovered at lower beta.  ``weights`` are reference-design
    weights (not posterior weights), and the component density remains exact
    and normalized in physical q_Y coordinates.
    """

    def __init__(self, components, weights):
        self.components = tuple(components)
        self.weights = np.asarray(weights, dtype=float)
        self.dimension = self.dim = 9
        if not self.components or len(self.components) != len(self.weights):
            raise ValueError("components and weights must be non-empty and have equal length")
        if not all(isinstance(component, VariationalReference) for component in self.components):
            raise TypeError("components must be VariationalReference instances")
        if not np.isfinite(self.weights).all() or np.any(self.weights < 0.0) or self.weights.sum() <= 0.0:
            raise ValueError("weights must be finite, non-negative, and sum to a positive value")
        self.weights = self.weights / self.weights.sum()
        self._log_weights = np.log(self.weights)

    def sample(self, n, rng=None):
        generator = np.random.default_rng() if rng is None else rng
        n = int(n)
        choice = generator.choice(len(self.components), size=n, p=self.weights)
        result = np.empty((n, 9))
        for index, component in enumerate(self.components):
            selected = np.flatnonzero(choice == index)
            if len(selected):
                result[selected] = component.sample(len(selected), generator)
        return result

    def log_prob(self, y):
        rows, single = _rows(y)
        values = np.vstack([component.log_prob(rows) for component in self.components])
        result = _logsumexp(values + self._log_weights[:, None])
        return float(result[0]) if single else result

    def save(self, path):
        path = Path(path)
        np.savez_compressed(
            path,
            means=np.stack([component.mean for component in self.components]),
            factors=np.stack([component.factor for component in self.components]),
            weights=self.weights,
            tail_fraction=np.asarray([component.tail_fraction for component in self.components]),
            tail_scale=np.asarray([component.tail_scale for component in self.components]),
            tail_df=np.asarray([component.tail_df for component in self.components]),
            parameter_names=np.asarray(PARAMETER_NAMES),
        )
        path.with_suffix(path.suffix + ".json").write_text(json.dumps({
            "component": "tempered_svi_mixture",
            "coordinate_system": "t0, log(tE), u0, log(rho), log(q), log(s), alpha, piEN, piEE",
            "weights": self.weights.tolist(),
        }, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        values = np.load(Path(path))
        components = [
            VariationalReference(values["means"][index], values["factors"][index],
                                 tail_fraction=values["tail_fraction"][index],
                                 tail_scale=values["tail_scale"][index], tail_df=values["tail_df"][index])
            for index in range(len(values["weights"]))
        ]
        return cls(components, values["weights"])

    def optimizer_space(self, log_indices=(4, 5)):
        return OptimizerSpaceReference(self, log_indices)


class OptimizerSpaceReference:
    """Normalized coordinate wrapper satisfying the LAPS/pocoMC protocol."""

    def __init__(self, physical_reference, log_indices=(4, 5)):
        self.physical_reference = physical_reference
        self.log_indices = tuple(int(index) for index in log_indices)
        self.dim = self.dimension = physical_reference.dimension

    def sample(self, n, rng=None):
        u = self.physical_reference.sample(n, rng=rng)
        u[:, self.log_indices] = np.log(u[:, self.log_indices])
        return u

    def log_prob(self, u):
        rows, single = _rows(u)
        y = rows.copy()
        y[:, self.log_indices] = np.exp(y[:, self.log_indices])
        value = self.physical_reference.log_prob(y) + rows[:, self.log_indices].sum(axis=1)
        return float(value[0]) if single else value


class GaussianConditionalReference:
    """Weighted Gaussian approximation to an optimizer-space ``z | y`` block.

    It implements LAPS's conditional-block protocol and is intentionally
    independent of the physical q_Y transform.  In combination with
    :meth:`VariationalReference.optimizer_space` it gives the normalized joint
    control ``q_Y(y) q_Z(z|y)`` required to assess q0 bridge geometry.
    """

    def __init__(self, mean_y, mean_z, gain, factor):
        self.mean_y = np.asarray(mean_y, dtype=float)
        self.mean_z = np.asarray(mean_z, dtype=float)
        self.gain = np.asarray(gain, dtype=float)
        self.factor = np.asarray(factor, dtype=float)
        self.dim_y = len(self.mean_y)
        self.dim = len(self.mean_z)
        if self.gain.shape != (self.dim, self.dim_y) or self.factor.shape != (self.dim, self.dim):
            raise ValueError("incompatible conditional Gaussian dimensions")
        self._log_det = float(np.log(np.diag(self.factor)).sum())

    @classmethod
    def fit(cls, joint_samples, *, dim_y, weights=None):
        samples = np.asarray(joint_samples, dtype=float)
        if samples.ndim != 2 or not np.isfinite(samples).all() or not 0 < dim_y < samples.shape[1]:
            raise ValueError("joint_samples must be finite (n, dim_y + dim_z) values")
        n, dim = samples.shape
        if weights is None:
            weights = np.full(n, 1.0 / n)
        else:
            weights = np.asarray(weights, dtype=float).reshape(-1)
            if weights.shape != (n,) or np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
                raise ValueError("invalid conditional weights")
            weights = weights / weights.sum()
        mean = weights @ samples
        centered = samples - mean
        covariance = (centered * weights[:, None]).T @ centered / max(1.0 - np.sum(weights**2), np.finfo(float).eps)
        covariance = (covariance + covariance.T) / 2
        yy = covariance[:dim_y, :dim_y]
        zy = covariance[dim_y:, :dim_y]
        zz = covariance[dim_y:, dim_y:]
        scale = max(1.0, float(np.max(np.diag(covariance))))
        yy += np.eye(dim_y) * 1e-12 * scale
        gain = np.linalg.solve(yy, zy.T).T
        conditional = (zz - gain @ zy.T + (zz - gain @ zy.T).T) / 2
        conditional += np.eye(dim - dim_y) * 1e-12 * scale
        return cls(mean[:dim_y], mean[dim_y:], gain, np.linalg.cholesky(conditional))

    def _mean(self, y):
        return self.mean_z + (y - self.mean_y) @ self.gain.T

    def sample_conditioned(self, y, rng=None):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if y.shape[1] != self.dim_y:
            raise ValueError(f"expected y with {self.dim_y} columns")
        generator = np.random.default_rng() if rng is None else rng
        return self._mean(y) + generator.normal(size=(len(y), self.dim)) @ self.factor.T

    def log_prob_conditioned(self, z, y):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        z = np.atleast_2d(np.asarray(z, dtype=float))
        if y.shape != (len(y), self.dim_y) or z.shape != (len(y), self.dim):
            raise ValueError("conditional rows have incompatible shapes")
        whitened = np.linalg.solve(self.factor, (z - self._mean(y)).T).T
        return -0.5 * (self.dim * _LOG_2PI + np.sum(whitened * whitened, axis=1)) - self._log_det


class GaussianMixtureMarginalReference:
    """Marginal ``q_Y`` of a shared-covariance Gaussian-mixture joint."""

    def __init__(self, centers, factor, weights):
        self.centers = np.asarray(centers, dtype=float)
        self.factor = np.asarray(factor, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.dim = self.dimension = self.centers.shape[1]
        self._log_det = float(np.log(np.diag(self.factor)).sum())
        self._log_weights = np.log(self.weights / self.weights.sum())

    def _component_log_prob(self, x):
        delta = x[:, None, :] - self.centers[None, :, :]
        whitened = np.linalg.solve(self.factor, delta.reshape(-1, self.dim).T).T.reshape(delta.shape)
        return -0.5 * (self.dim * _LOG_2PI + np.sum(whitened * whitened, axis=2)) - self._log_det

    def sample(self, n, rng=None):
        generator = np.random.default_rng() if rng is None else rng
        choice = generator.choice(len(self.weights), size=int(n), p=self.weights / self.weights.sum())
        return self.centers[choice] + generator.normal(size=(int(n), self.dim)) @ self.factor.T

    def log_prob(self, y):
        rows = np.atleast_2d(np.asarray(y, dtype=float))
        result = _logsumexp((self._component_log_prob(rows) + self._log_weights).T)
        return float(result[0]) if np.asarray(y).ndim == 1 else result


class GaussianMixtureConditionalReference:
    """Exact ``q_Z(z|y)`` for :class:`GaussianMixtureJointReference`."""

    def __init__(self, centers_y, centers_z, factor_y, gain, factor_z, weights):
        self.centers_y = np.asarray(centers_y, dtype=float)
        self.centers_z = np.asarray(centers_z, dtype=float)
        self.factor_y = np.asarray(factor_y, dtype=float)
        self.gain = np.asarray(gain, dtype=float)
        self.factor_z = np.asarray(factor_z, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.dim_y = self.centers_y.shape[1]
        self.dim = self.centers_z.shape[1]
        self._ldy = float(np.log(np.diag(self.factor_y)).sum())
        self._ldz = float(np.log(np.diag(self.factor_z)).sum())
        self._log_weights = np.log(self.weights / self.weights.sum())

    def _log_y(self, y):
        delta = y[:, None, :] - self.centers_y[None, :, :]
        whitened = np.linalg.solve(self.factor_y, delta.reshape(-1, self.dim_y).T).T.reshape(delta.shape)
        return -0.5 * (self.dim_y * _LOG_2PI + np.sum(whitened * whitened, axis=2)) - self._ldy

    def _means_z(self, y):
        return self.centers_z[None, :, :] + (y[:, None, :] - self.centers_y[None, :, :]) @ self.gain.T

    def sample_conditioned(self, y, rng=None):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        generator = np.random.default_rng() if rng is None else rng
        log_weights = self._log_y(y) + self._log_weights
        log_weights -= _logsumexp(log_weights.T)[:, None]
        uniform = generator.random(len(y))
        choice = (np.cumsum(np.exp(log_weights), axis=1) < uniform[:, None]).sum(axis=1)
        means = self._means_z(y)[np.arange(len(y)), choice]
        return means + generator.normal(size=(len(y), self.dim)) @ self.factor_z.T

    def log_prob_conditioned(self, z, y):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        z = np.atleast_2d(np.asarray(z, dtype=float))
        means = self._means_z(y)
        delta = z[:, None, :] - means
        whitened = np.linalg.solve(self.factor_z, delta.reshape(-1, self.dim).T).T.reshape(delta.shape)
        log_z = -0.5 * (self.dim * _LOG_2PI + np.sum(whitened * whitened, axis=2)) - self._ldz
        joint = _logsumexp((self._log_y(y) + log_z + self._log_weights).T)
        marginal = _logsumexp((self._log_y(y) + self._log_weights).T)
        return joint - marginal


class GaussianMixtureJointReference:
    """Fit a conditional Gaussian-mixture ``q_Y(y)q_Z(z|y)`` control."""

    @classmethod
    def fit(cls, joint_samples, *, dim_y, weights=None, components=128, bandwidth=0.5, seed=0):
        samples = np.asarray(joint_samples, dtype=float)
        if samples.ndim != 2 or not np.isfinite(samples).all() or not 0 < dim_y < samples.shape[1]:
            raise ValueError("invalid joint_samples")
        n, dim = samples.shape
        if weights is None:
            weights = np.full(n, 1.0 / n)
        else:
            weights = np.asarray(weights, dtype=float).reshape(-1)
            if weights.shape != (n,) or np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
                raise ValueError("invalid mixture weights")
            weights = weights / weights.sum()
        generator = np.random.default_rng(seed)
        indices = generator.choice(n, size=min(int(components), n), replace=True, p=weights)
        centers = samples[indices]
        mean = weights @ samples
        centered = samples - mean
        covariance = (centered * weights[:, None]).T @ centered / max(1.0 - np.sum(weights**2), np.finfo(float).eps)
        covariance = (covariance + covariance.T) / 2 * float(bandwidth) ** 2
        scale = max(1.0, float(np.max(np.diag(covariance))))
        covariance += np.eye(dim) * 1e-12 * scale
        yy, zy, zz = covariance[:dim_y, :dim_y], covariance[dim_y:, :dim_y], covariance[dim_y:, dim_y:]
        factor_y = np.linalg.cholesky(yy)
        gain = np.linalg.solve(yy, zy.T).T
        conditional = (zz - gain @ zy.T + (zz - gain @ zy.T).T) / 2 + np.eye(dim - dim_y) * 1e-12 * scale
        weights_component = np.full(len(centers), 1.0 / len(centers))
        marginal = GaussianMixtureMarginalReference(centers[:, :dim_y], factor_y, weights_component)
        conditional_ref = GaussianMixtureConditionalReference(
            centers[:, :dim_y], centers[:, dim_y:], factor_y, gain, np.linalg.cholesky(conditional), weights_component,
        )
        instance = cls()
        instance.marginal = marginal
        instance.conditional = conditional_ref
        instance.dim = dim
        instance.dim_y = dim_y
        return instance

    def sample(self, n, rng=None):
        y = self.marginal.sample(n, rng=rng)
        return np.c_[y, self.conditional.sample_conditioned(y, rng=rng)]

    def log_prob(self, u):
        rows = np.atleast_2d(np.asarray(u, dtype=float))
        value = self.marginal.log_prob(rows[:, :self.dim_y]) + self.conditional.log_prob_conditioned(rows[:, self.dim_y:], rows[:, :self.dim_y])
        return float(value[0]) if np.asarray(u).ndim == 1 else value

    def save(self, path):
        """Persist the normalized joint mixture without sampler state."""
        path = Path(path)
        np.savez_compressed(
            path,
            centers_y=self.conditional.centers_y,
            centers_z=self.conditional.centers_z,
            factor_y=self.conditional.factor_y,
            gain=self.conditional.gain,
            factor_z=self.conditional.factor_z,
            weights=self.conditional.weights,
        )
        path.with_suffix(path.suffix + ".json").write_text(json.dumps({
            "component": "gaussian_mixture_joint_reference",
            "dim_y": self.dim_y,
            "dim": self.dim,
        }, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        values = np.load(path)
        config = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        conditional = GaussianMixtureConditionalReference(
            values["centers_y"], values["centers_z"], values["factor_y"], values["gain"], values["factor_z"], values["weights"],
        )
        instance = cls()
        instance.marginal = GaussianMixtureMarginalReference(values["centers_y"], values["factor_y"], values["weights"])
        instance.conditional = conditional
        instance.dim_y = int(config["dim_y"])
        instance.dim = int(config["dim"])
        return instance


__all__ = ["GaussianConditionalReference", "GaussianMixtureJointReference", "OptimizerSpaceReference", "PARAMETER_NAMES", "TemperedVariationalMixtureReference", "VariationalReference"]
