"""Internal Bayesian source-photometry and measurement-noise components."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from .priors import LogFlat, Uniform


#: ``k_<dataset>`` defaults to an improper ``LogFlat()`` prior (Jeffreys /
#: scale-invariant), matching the flux priors' philosophy: a light curve's
#: own chi-square information already identifies its error rescale (the
#: profile likelihood in k is a proper, single-peaked function of k alone,
#: diverging to -inf as k -> 0 or k -> inf).  Even alongside a residual GP,
#: the GP's own weakly-informative hyperprior on its amplitude already makes
#: the joint posterior proper along whatever near-degenerate ridge exists
#: between k and the GP amplitude -- pulling a proper prior through an
#: invertible reparameterization keeps it proper.  A bounded prior is
#: therefore not required for propriety; per-dataset callers may pass any
#: :mod:`moasarc.dist` prior (e.g. ``LogUniform(k_min, k_max)``) via
#: ``model.photometry.k(dataset, prior)``, or fix it outright via
#: ``model.photometry.k(dataset, fix=value)`` -- fixing at exactly 1.0 is
#: mathematically identical to disabling the rescale.
def _default_k_prior():
    return LogFlat()


#: An additive error floor ("jitter"/e_min) is non-dimensionalized against the
#: representative quoted error, following the invariant-prior derivation in
#: docs/core-design.md section 0: with ``A = k * sigma_star`` the multiplicative
#: contribution and ``S`` the additive floor, ``phi = arctan(S / A) in (0, pi/2)``
#: is flat under "no preference between multiplicative and additive noise" and
#: reduces to ``r = tan(phi) = S / (k * sigma_star) ~ Half-Cauchy(1)``.  This is
#: the default prior offered by ``model.photometry.jitter(dataset)``; callers
#: may substitute any other prior on ``phi`` or fix it via ``fix=value``.
def _default_phi_prior():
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


def _validate_prior(prior, *, label):
    if not hasattr(prior, "bounds") or not hasattr(prior, "jax_log_prob"):
        raise TypeError(f"{label} must be a moasarc.dist prior instance")
    return prior


@dataclass(frozen=True)
class _PhotometricNoise:
    """Internal residual error model layered on fixed data renormalization.

    The public model does not expose this object directly; it is built and
    mutated by ``model.photometry(...)`` and ``model.photometry.k()``/
    ``.jitter()``.  Every dataset always carries an active ``k_<dataset>``
    scale parameter -- sampled under ``scale_priors[dataset]`` by default, or
    resolved from ``model._fixed`` when the caller fixed it.  ``jitter`` is
    opt-in per dataset: ``jitter_priors``/``model._fixed`` only ever contain
    entries for datasets a caller explicitly activated via ``.jitter(...)``;
    datasets absent from both get no ``phi_<dataset>`` parameter and no
    additive floor at all.  Profile (non-joint) likelihoods construct the
    empty variant via :meth:`disabled`, which fixes every dataset's scale to
    an implicit 1.0 with no parameters and no jitter.
    """

    scale_priors: Mapping[str, Any] = field(default_factory=dict)
    jitter_priors: Mapping[str, Any] = field(default_factory=dict)
    sigma_star: Mapping[str, float] = field(default_factory=dict)
    disabled_datasets: frozenset = field(default_factory=frozenset)

    @classmethod
    def defaults(cls, dataset_names):
        return cls(
            scale_priors={name: _default_k_prior() for name in dataset_names},
            jitter_priors={},
            sigma_star={},
        )

    @classmethod
    def disabled(cls, dataset_names):
        """The fixed-scale-of-1, no-jitter variant used by profile likelihoods."""

        return cls(scale_priors={}, jitter_priors={}, sigma_star={}, disabled_datasets=frozenset(dataset_names))

    def set_scale_prior(self, dataset, prior):
        self.scale_priors[dataset] = _validate_prior(prior, label="k prior")

    def set_jitter_prior(self, dataset, prior, *, sigma_star):
        self.jitter_priors[dataset] = _validate_prior(prior, label="jitter prior")
        self.sigma_star[dataset] = float(sigma_star)

    def set_jitter_sigma_star(self, dataset, sigma_star):
        self.sigma_star[dataset] = float(sigma_star)

    def required_parameters(self, dataset_names):
        names = []
        for dataset in dataset_names:
            if dataset not in self.disabled_datasets:
                names.append(f"k_{dataset}")
            if dataset in self.jitter_priors:
                names.append(f"phi_{dataset}")
        return tuple(names)

    def register(self, model, dataset_names):
        for dataset in dataset_names:
            if dataset in self.disabled_datasets:
                continue
            name = f"k_{dataset}"
            if name not in model.param_names and name not in model._fixed:
                model.prior(name, self.scale_priors[dataset])
            prior = self.jitter_priors.get(dataset)
            if prior is not None:
                name = f"phi_{dataset}"
                if name not in model.param_names and name not in model._fixed:
                    model.prior(name, prior)

    def error(self, data, values):
        import jax.numpy as jnp

        if data.name in self.disabled_datasets:
            scale = jnp.asarray(1.0, dtype=jnp.float64)
        else:
            scale = values[f"k_{data.name}"]
        fixed = jnp.asarray(data.effective_flux_err, dtype=jnp.float64)
        phi_name = f"phi_{data.name}"
        if phi_name in values:
            phi = values[phi_name]
            sigma_star = jnp.asarray(self.sigma_star[data.name], dtype=jnp.float64)
            floor = sigma_star * jnp.tan(phi)
            return scale * jnp.sqrt(fixed**2 + floor**2)
        return scale * fixed

    def metadata(self):
        meta = {
            "k_datasets": sorted(self.scale_priors),
            "jitter_datasets": sorted(self.jitter_priors),
        }
        k_bounds = {}
        for dataset, prior in self.scale_priors.items():
            lower, upper = prior.bounds()
            if math.isfinite(lower) and math.isfinite(upper):
                k_bounds[dataset] = (float(lower), float(upper))
        if k_bounds:
            meta["k_bounds"] = k_bounds
        phi_bounds = {
            dataset: tuple(float(bound) for bound in prior.bounds())
            for dataset, prior in self.jitter_priors.items()
        }
        if phi_bounds:
            meta["phi_bounds"] = phi_bounds
        if self.sigma_star:
            meta["sigma_star"] = dict(self.sigma_star)
        return meta


__all__ = []
