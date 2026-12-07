"""Backend-neutral one-dimensional priors.

Priors live in physical parameter space.  A :class:`~moasarc.BayesModel` may use a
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

    def jax_log_prob(self, value):
        """JAX-compatible physical-space log density.

        HMC targets require this method to remain differentiable for traced
        scalar inputs.  Custom priors may implement the same small protocol.
        """
        raise NotImplementedError


class Flat(Prior):
    """Improper flat prior on the real line.

    This is appropriate for samplers whose posterior is made proper by other
    terms.  It deliberately has no finite optimisation bounds; bounded global
    optimisers should therefore receive explicit bounds from their caller.
    """

    def bounds(self):
        return -math.inf, math.inf

    def log_prob(self, value):
        value = float(value)
        return 0.0 if math.isfinite(value) else float("-inf")

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        return jnp.where(jnp.isfinite(value), 0.0, -jnp.inf)


class LogFlat(Prior):
    """Improper log-uniform prior on positive values, without box support.

    With the default log optimiser transform its ``-log(value)`` density and
    transform Jacobian cancel.  This retains the usual scale-invariant
    parameterization while removing artificial lower and upper cutoffs.
    """

    optimizer_transform = "log"

    def bounds(self):
        return 0.0, math.inf

    def log_prob(self, value):
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            return float("-inf")
        return -math.log(value)

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        safe = jnp.where(value > 0.0, value, 1.0)
        density = -jnp.log(safe)
        valid = jnp.isfinite(value) & (value > 0.0)
        return jnp.where(valid, density, -jnp.inf)


class Uniform(Prior):
    """Uniform density on the closed interval ``[lower, upper]``."""

    def __init__(self, lower=-1.0e15, upper=1.0e15):
        self.lower = float(lower)
        self.upper = float(upper)
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError("Uniform bounds must be finite")
        if not self.lower < self.upper:
            raise ValueError("Uniform upper bound must exceed lower bound")
        self._log_norm = -math.log(self.upper - self.lower)

    def bounds(self):
        return self.lower, self.upper

    def log_prob(self, value):
        value = float(value)
        if not math.isfinite(value) or value < self.lower or value > self.upper:
            return float("-inf")
        return self._log_norm

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        valid = jnp.isfinite(value) & (value >= self.lower) & (value <= self.upper)
        return jnp.where(valid, self._log_norm, -jnp.inf)


class Normal(Prior):
    """Normal density, with finite optimizer bounds at ``mean ± 10 sigma``."""

    def __init__(self, mean, sigma):
        self.mean = float(mean)
        self.sigma = float(sigma)
        if not math.isfinite(self.mean):
            raise ValueError("Normal mean must be finite")
        if not math.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError("Normal sigma must be finite and positive")
        self._log_norm = -math.log(self.sigma) - 0.5 * math.log(2.0 * math.pi)

    def bounds(self):
        return self.mean - 10.0 * self.sigma, self.mean + 10.0 * self.sigma

    def log_prob(self, value):
        value = float(value)
        if not math.isfinite(value):
            return float("-inf")
        z = (value - self.mean) / self.sigma
        return self._log_norm - 0.5 * z * z

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        z = (value - self.mean) / self.sigma
        density = self._log_norm - 0.5 * z * z
        return jnp.where(jnp.isfinite(value), density, -jnp.inf)


class LogNormal(Prior):
    """Normalized log-normal density in the physical variable."""

    optimizer_transform = "log"

    def __init__(self, scale, sigma_log):
        self.scale = float(scale)
        self.sigma_log = float(sigma_log)
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("LogNormal scale must be finite and positive")
        if not math.isfinite(self.sigma_log) or self.sigma_log <= 0.0:
            raise ValueError("LogNormal sigma_log must be finite and positive")
        self._log_norm = -math.log(self.sigma_log) - 0.5 * math.log(2.0 * math.pi)

    def bounds(self):
        return 0.0, math.inf

    def initial(self):
        return self.scale

    def log_prob(self, value):
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            return float("-inf")
        z = math.log(value / self.scale) / self.sigma_log
        return self._log_norm - 0.5 * z * z - math.log(value)

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        valid = jnp.isfinite(value) & (value > 0.0)
        safe = jnp.where(valid, value, 1.0)
        z = jnp.log(safe / self.scale) / self.sigma_log
        density = self._log_norm - 0.5 * z * z - jnp.log(safe)
        return jnp.where(valid, density, -jnp.inf)


class HalfCauchy(Prior):
    """Half-Cauchy density on a positive physical parameter."""

    optimizer_transform = "log"

    def __init__(self, scale=1.0):
        self.scale = float(scale)
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("HalfCauchy scale must be finite and positive")
        self._log_norm = math.log(2.0 / math.pi / self.scale)

    def bounds(self):
        return 0.0, math.inf

    def initial(self):
        """The median is an interior point of the positive sampler chart."""
        return self.scale

    def log_prob(self, value):
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            return float("-inf")
        return self._log_norm - math.log1p((value / self.scale) ** 2)

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        safe = jnp.where(value > 0.0, value, 1.0)
        density = self._log_norm - jnp.log1p((safe / self.scale) ** 2)
        valid = jnp.isfinite(value) & (value > 0.0)
        return jnp.where(valid, density, -jnp.inf)


class Cauchy(Prior):
    """Cauchy density on the real line, sampled in identity coordinates.

    ``Cauchy(0, s)`` is the symmetric extension of ``HalfCauchy(s)``: for a
    parameter that enters the likelihood only through its square (such as the
    photometric ``error_floor_ratio``) the posterior of ``|value|`` under this
    prior equals the HalfCauchy posterior, while the sampler coordinate stays
    smooth through zero instead of opening a one-sided log-chart funnel.
    """

    def __init__(self, loc=0.0, scale=1.0):
        self.loc = float(loc)
        self.scale = float(scale)
        if not math.isfinite(self.loc):
            raise ValueError("Cauchy loc must be finite")
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("Cauchy scale must be finite and positive")
        self._log_norm = -math.log(math.pi * self.scale)

    def bounds(self):
        return -math.inf, math.inf

    def initial(self):
        return self.loc

    def log_prob(self, value):
        value = float(value)
        if not math.isfinite(value):
            return float("-inf")
        return self._log_norm - math.log1p(((value - self.loc) / self.scale) ** 2)

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        density = self._log_norm - jnp.log1p(((value - self.loc) / self.scale) ** 2)
        return jnp.where(jnp.isfinite(value), density, -jnp.inf)


class CmdFluxSupport(Prior):
    """Positive log-coordinate support for a jointly modelled CMD flux.

    This is intentionally not a source-flux prior: its zero log-density only
    declares the positive, unbounded physical variable needed by the
    reference/ratio sampler chart.  A ``joint_cmd`` Galactic provider supplies
    the normalized source density and flux-to-magnitude Jacobian instead.
    """

    optimizer_transform = "log"
    galactic_cmd_support = True

    def bounds(self):
        return 0.0, math.inf

    def initial(self):
        return 1.0

    def log_prob(self, value):
        value = float(value)
        return 0.0 if math.isfinite(value) and value > 0.0 else float("-inf")

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        valid = jnp.isfinite(value) & (value > 0.0)
        return jnp.where(valid, 0.0, -jnp.inf)


class LogUniform(Prior):
    """Jeffreys density on a positive interval, sampled in log coordinates."""

    optimizer_transform = "log"

    def __init__(self, lower, upper):
        self.lower = float(lower)
        self.upper = float(upper)
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError("LogUniform bounds must be finite")
        if self.lower <= 0.0:
            raise ValueError("LogUniform lower bound must be positive")
        if not self.lower < self.upper:
            raise ValueError("LogUniform upper bound must exceed lower bound")
        self._log_norm = -math.log(math.log(self.upper / self.lower))

    def bounds(self):
        return self.lower, self.upper

    def log_prob(self, value):
        value = float(value)
        if not math.isfinite(value) or value < self.lower or value > self.upper:
            return float("-inf")
        return self._log_norm - math.log(value)

    def jax_log_prob(self, value):
        import jax.numpy as jnp

        safe = jnp.where(value > 0.0, value, 1.0)
        density = self._log_norm - jnp.log(safe)
        valid = (
            jnp.isfinite(value)
            & (value >= self.lower)
            & (value <= self.upper)
        )
        return jnp.where(valid, density, -jnp.inf)


class SoftLogUniform(Prior):
    """Log-uniform density on a positive interval with smooth log-space edges.

    ``p(x) = taper(log x) / x`` with sigmoid tapers of width ``width`` (in log x)
    at ``lower`` and ``upper`` and an analytic normalisation, so the density is
    proper and differentiable (no ``-inf`` wall).  Intended for derived physical
    quantities, e.g. ``model.galactic_prior(..., derived_priors=...)``.
    """

    optimizer_transform = "log"

    def __init__(self, lower, upper, width=0.1):
        self.lower, self.upper, self.width = float(lower), float(upper), float(width)
        if not (0.0 < self.lower < self.upper) or self.width <= 0.0:
            raise ValueError("SoftLogUniform needs 0 < lower < upper and width > 0")
        log_width = math.log(self.upper / self.lower)
        self._log_norm = math.log(log_width) - math.log(-math.expm1(-log_width / self.width))

    def bounds(self):
        return 0.0, math.inf

    def log_prob(self, value):
        import jax.numpy as jnp

        return float(self.jax_log_prob(jnp.asarray(float(value))))

    def jax_log_prob(self, value):
        import jax
        import jax.numpy as jnp

        valid = jnp.isfinite(value) & (value > 0.0)
        log_x = jnp.log(jnp.where(valid, value, 1.0))
        taper = jax.nn.log_sigmoid((log_x - math.log(self.lower)) / self.width) + (
            jax.nn.log_sigmoid((math.log(self.upper) - log_x) / self.width)
        )
        return jnp.where(valid, -log_x + taper - self._log_norm, -jnp.inf)


class SoftCeiling(Prior):
    """Smooth one-sided upper taper ``log_sigmoid((ceiling - x) / width)``.

    Close to zero well below ``ceiling`` and falling off linearly above it, so
    HMC is deflected before a derived quantity (e.g. the source distance
    ``DS``) reaches a region where a density backend loses support.  It is
    deliberately unnormalized: a soft nudge for derived quantities, not a
    proper prior.
    """

    optimizer_transform = "identity"

    def __init__(self, ceiling, width):
        self.ceiling, self.width = float(ceiling), float(width)
        if not math.isfinite(self.ceiling) or not (self.width > 0.0):
            raise ValueError("SoftCeiling needs a finite ceiling and width > 0")

    def bounds(self):
        return -math.inf, math.inf

    def log_prob(self, value):
        import jax.numpy as jnp

        return float(self.jax_log_prob(jnp.asarray(float(value))))

    def jax_log_prob(self, value):
        import jax

        return jax.nn.log_sigmoid((self.ceiling - value) / self.width)


__all__ = [
    "Prior", "Flat", "LogFlat", "LogNormal", "HalfCauchy", "Cauchy", "CmdFluxSupport",
    "Uniform", "Normal", "LogUniform", "SoftLogUniform", "SoftCeiling",
]
