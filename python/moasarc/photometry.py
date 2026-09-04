"""Internal Bayesian source-photometry and measurement-noise components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .priors import Flat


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

    The public model does not expose this object.  Joint models use ``Flat``
    on ``log(k)`` by default; profile models construct the fixed-scale variant.
    """

    scale_prior: Any = field(default_factory=Flat)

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
        return {
            "scale": self.scale_prior is not None,
        }


__all__ = []
