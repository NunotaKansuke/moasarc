"""Internal Bayesian source-photometry and measurement-noise components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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

    The public model does not expose this object. Joint models require every
    ``log(k)`` to be explicitly fixed or assigned a prior.
    """

    scale_prior: Any = None

    def required_parameters(self, dataset_names):
        names = []
        for dataset in dataset_names:
            if self.scale_prior is not None:
                names.append(f"log_k_{dataset}")
        return tuple(names)

    def error(self, data, values):
        import jax.numpy as jnp

        scale = jnp.asarray(1.0, dtype=jnp.float64)
        if self.scale_prior is not None:
            scale = jnp.exp(values[f"log_k_{data.name}"])
        fixed = jnp.asarray(data.effective_flux_err, dtype=jnp.float64)
        return scale * fixed

    def metadata(self):
        return {
            "scale": "explicit",
        }


__all__ = []
