"""Internal Bayesian source-photometry and measurement-noise components."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from .priors import Flat, Uniform


#: ``log(k)`` defaults to an improper ``Flat()`` prior, matching the flux
#: priors' philosophy: a light curve's own chi-square information already
#: identifies its error rescale (the profile likelihood in k is a proper,
#: single-peaked function of k alone, diverging to -inf as k -> 0 or k -> inf).
#: Even alongside a residual GP, the GP's own weakly-informative hyperprior on
#: its amplitude already makes the joint posterior proper along whatever
#: near-degenerate ridge exists between k and the GP amplitude -- pulling a
#: proper prior through an invertible reparameterization keeps it proper.  A
#: box on k is therefore not required for propriety; it is optional, dataset-
#: scale-dependent tuning (see :func:`_log_k_prior`), not a default.
DEFAULT_K_MIN = 0.2
DEFAULT_K_MAX = 5.0


def _log_k_prior(k_min=DEFAULT_K_MIN, k_max=DEFAULT_K_MAX):
    k_min = float(k_min)
    k_max = float(k_max)
    if not (math.isfinite(k_min) and math.isfinite(k_max)):
        raise ValueError("k bounds must be finite")
    if not (0.0 < k_min < 1.0 < k_max):
        raise ValueError(
            "error-scale bounds must satisfy 0 < k_min < 1 < k_max; "
            f"got k_min={k_min!r}, k_max={k_max!r}"
        )
    return Uniform(math.log(k_min), math.log(k_max))


#: An additive error floor ("jitter"/e_min) is non-dimensionalized against the
#: representative quoted error, following the invariant-prior derivation in
#: docs/core-design.md section 0: with ``A = k * sigma_star`` the multiplicative
#: contribution and ``S`` the additive floor, ``phi = arctan(S / A) in (0, pi/2)``
#: is flat under "no preference between multiplicative and additive noise" and
#: reduces to ``r = tan(phi) = S / (k * sigma_star) ~ Half-Cauchy(1)``.  ``k``
#: itself keeps its existing bounded box (its own insurance against degenerating
#: with a residual GP amplitude) instead of the fully improper Jeffreys ``1/k``
#: the pure invariance argument would otherwise suggest.
def _phi_prior():
    return Uniform(0.0, math.pi / 2.0)


@dataclass(frozen=True)
class _SourcePhotometry:
    """Internal source-flux configuration selected by ``BayesModel.photometry``."""

    reference: str

    def __post_init__(self):
        reference = str(self.reference)
        if not reference:
            raise ValueError("photometry reference must be a dataset name")
        object.__setattr__(self, "reference", reference)

    def validate(self, dataset_names):
        if self.reference not in set(dataset_names):
            raise ValueError(
                f"photometry reference {self.reference!r} is not present; choose one of "
                + ", ".join(dataset_names)
            )

    def metadata(self):
        return {"reference": self.reference}


@dataclass(frozen=True)
class _PhotometricNoise:
    """Internal residual error model layered on fixed data renormalization.

    The public model does not expose this object.  Joint models sample
    ``log(k)`` under an improper ``Flat()`` prior by default, matching the
    flux priors' philosophy; ``k_bounds`` opts into a bounded box instead
    (dataset-scale-dependent tuning, not a default -- see
    :data:`DEFAULT_K_MIN`).  Profile models construct the fixed-scale variant
    with ``scale_prior=None``.
    """

    scale_prior: Any = field(default_factory=Flat)
    jitter_prior: Any = None
    sigma_star: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def sampled(cls, *, k=True, k_bounds=None, jitter=False, sigma_star=None):
        if not k:
            scale_prior = None
        elif k_bounds is None:
            scale_prior = Flat()
        else:
            k_min, k_max = k_bounds
            scale_prior = _log_k_prior(k_min, k_max)
        jitter_prior = _phi_prior() if jitter else None
        if jitter and not sigma_star:
            raise ValueError("jitter=True requires a non-empty sigma_star mapping")
        return cls(
            scale_prior=scale_prior,
            jitter_prior=jitter_prior,
            sigma_star=dict(sigma_star) if jitter else {},
        )

    def required_parameters(self, dataset_names):
        names = []
        for dataset in dataset_names:
            if self.scale_prior is not None:
                names.append(f"log_k_{dataset}")
            if self.jitter_prior is not None:
                names.append(f"phi_{dataset}")
        return tuple(names)

    def register(self, model, dataset_names):
        for dataset in dataset_names:
            if self.scale_prior is not None:
                name = f"log_k_{dataset}"
                if name not in model.param_names and name not in model._fixed:
                    model.prior(name, self.scale_prior)
            if self.jitter_prior is not None:
                name = f"phi_{dataset}"
                if name not in model.param_names and name not in model._fixed:
                    model.prior(name, self.jitter_prior)

    def error(self, data, values):
        import jax.numpy as jnp

        scale = jnp.asarray(1.0, dtype=jnp.float64)
        if self.scale_prior is not None:
            scale = jnp.exp(values[f"log_k_{data.name}"])
        fixed = jnp.asarray(data.effective_flux_err, dtype=jnp.float64)
        if self.jitter_prior is not None:
            phi = values[f"phi_{data.name}"]
            sigma_star = jnp.asarray(self.sigma_star[data.name], dtype=jnp.float64)
            floor = sigma_star * jnp.tan(phi)
            return scale * jnp.sqrt(fixed**2 + floor**2)
        return scale * fixed

    def metadata(self):
        meta = {"scale": self.scale_prior is not None, "jitter": self.jitter_prior is not None}
        if self.scale_prior is not None:
            lower, upper = self.scale_prior.bounds()
            if math.isfinite(lower) and math.isfinite(upper):
                meta["log_k_bounds"] = (float(lower), float(upper))
        if self.jitter_prior is not None:
            lower, upper = self.jitter_prior.bounds()
            meta["phi_bounds"] = (float(lower), float(upper))
            meta["sigma_star"] = dict(self.sigma_star)
        return meta


__all__ = []
