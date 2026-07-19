"""Backend-neutral one-dimensional priors.

Priors live in physical parameter space.  A :class:`~moasarc.Model` may use a
different optimizer-space coordinate and adds that coordinate transform's
Jacobian exactly once.
"""

from __future__ import annotations

import math


class Prior:
    """Small protocol implemented by all built-in priors."""

    optimizer_transform = "identity"

    def bounds(self):
        raise NotImplementedError

    def log_prob(self, value):
        raise NotImplementedError


class Uniform(Prior):
    """Uniform density on the closed interval ``[lower, upper]``."""

    def __init__(self, lower=-1.0e15, upper=1.0e15):
        self.lower = float(lower)
        self.upper = float(upper)
        if not self.lower < self.upper:
            raise ValueError("Uniform upper bound must exceed lower bound")
        self._log_norm = -math.log(self.upper - self.lower)

    def bounds(self):
        return self.lower, self.upper

    def log_prob(self, value):
        value = float(value)
        if value < self.lower or value > self.upper:
            return float("-inf")
        return self._log_norm


class Normal(Prior):
    """Normal density, with finite optimizer bounds at ``mean ± 10 sigma``."""

    def __init__(self, mean, sigma):
        self.mean = float(mean)
        self.sigma = float(sigma)
        if not math.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError("Normal sigma must be finite and positive")
        self._log_norm = -math.log(self.sigma) - 0.5 * math.log(2.0 * math.pi)

    def bounds(self):
        return self.mean - 10.0 * self.sigma, self.mean + 10.0 * self.sigma

    def log_prob(self, value):
        z = (float(value) - self.mean) / self.sigma
        return self._log_norm - 0.5 * z * z


class Flat(Prior):
    """Improper coordinate prior contributing exactly zero log-density.

    ``log_prob`` is identically ``0.0`` (an unnormalized Lebesgue measure on
    the whole real line); ``bounds()`` merely seeds optimizers and
    initializers.  Use this for sampling coordinates whose density is
    supplied entirely by a model term — e.g. the explicit theta-star mode,
    where ``log(theta*)`` receives its full density from the flux/theta-star
    relation term and the pointwise Galactic density.  Registering such a
    coordinate with any proper prior would double count.
    """

    def __init__(self, lower=-1.0e15, upper=1.0e15):
        self.lower = float(lower)
        self.upper = float(upper)
        if not self.lower < self.upper:
            raise ValueError("Flat upper bound must exceed lower bound")

    def bounds(self):
        return self.lower, self.upper

    def log_prob(self, value):
        del value
        return 0.0


class LogUniform(Prior):
    """Jeffreys density on a positive interval, sampled in log coordinates."""

    optimizer_transform = "log"

    def __init__(self, lower, upper):
        self.lower = float(lower)
        self.upper = float(upper)
        if self.lower <= 0.0:
            raise ValueError("LogUniform lower bound must be positive")
        if not self.lower < self.upper:
            raise ValueError("LogUniform upper bound must exceed lower bound")
        self._log_norm = -math.log(math.log(self.upper / self.lower))

    def bounds(self):
        return self.lower, self.upper

    def log_prob(self, value):
        value = float(value)
        if value < self.lower or value > self.upper:
            return float("-inf")
        return self._log_norm - math.log(value)


__all__ = ["Prior", "Uniform", "Normal", "LogUniform", "Flat"]
