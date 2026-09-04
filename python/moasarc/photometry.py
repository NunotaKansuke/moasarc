"""Internal Bayesian source-photometry and measurement-noise components."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .priors import Uniform


#: MB21333 keeps the per-dataset error rescale ``k`` inside a box as insurance:
#: the likelihood identifies it, but an improper prior lets it degenerate with a
#: residual GP.  The box is flat in ``log(k)`` and, following MB21333, must
#: straddle unity (``0 < k_min < 1 < k_max``).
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
    ``log(k)`` under a flat box prior (``dist.Uniform`` on ``log(k)``, straddling
    unity); profile models construct the fixed-scale variant with
    ``scale_prior=None``.  ``flux`` and blend priors are improper on purpose, but
    ``k`` deliberately keeps its box (see :data:`DEFAULT_K_MIN`).
    """

    scale_prior: Any = field(default_factory=_log_k_prior)

    @classmethod
    def sampled(cls, *, k_min=DEFAULT_K_MIN, k_max=DEFAULT_K_MAX):
        return cls(scale_prior=_log_k_prior(k_min, k_max))

    def required_parameters(self, dataset_names):
        names = []
        for dataset in dataset_names:
            if self.scale_prior is not None:
                names.append(f"log_k_{dataset}")
        return tuple(names)

    def register(self, model, dataset_names):
        for dataset in dataset_names:
            if self.scale_prior is not None:
                name = f"log_k_{dataset}"
                if name not in model.param_names and name not in model._fixed:
                    model.prior(name, self.scale_prior)

    def error(self, data, values):
        import jax.numpy as jnp

        scale = jnp.asarray(1.0, dtype=jnp.float64)
        if self.scale_prior is not None:
            scale = jnp.exp(values[f"log_k_{data.name}"])
        fixed = jnp.asarray(data.effective_flux_err, dtype=jnp.float64)
        return scale * fixed

    def metadata(self):
        meta = {"scale": self.scale_prior is not None}
        if self.scale_prior is not None:
            lower, upper = self.scale_prior.bounds()
            meta["log_k_bounds"] = (float(lower), float(upper))
        return meta


__all__ = []
