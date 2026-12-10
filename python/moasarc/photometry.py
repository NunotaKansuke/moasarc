"""Internal Bayesian source-photometry and measurement-noise components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass(frozen=True)
class _SourcePhotometry:
    """Internal source-flux configuration selected by ``BayesModel.photometry``."""

    reference: str
    flux_parameterization: str = "baseline_source"

    def __post_init__(self):
        reference = str(self.reference)
        if not reference:
            raise ValueError("photometry reference must be a dataset name")
        parameterization = str(self.flux_parameterization).lower()
        aliases = {
            "source_blend": "independent",
            "independent_source_blend": "independent",
            "baseline": "baseline_source",
            "baseline_plus_source": "baseline_source",
        }
        parameterization = aliases.get(parameterization, parameterization)
        if parameterization not in {"independent", "baseline_source"}:
            raise ValueError(
                "flux_parameterization must be 'independent' or "
                "'baseline_source'"
            )
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "flux_parameterization", parameterization)

    def validate(self, dataset_names):
        if self.reference not in set(dataset_names):
            raise ValueError(
                f"photometry reference {self.reference!r} is not present; choose one of "
                + ", ".join(dataset_names)
            )

    def metadata(self):
        return {
            "reference": self.reference,
            "flux_parameterization": self.flux_parameterization,
        }


@dataclass(frozen=True)
class PhotometricNoiseConfig:
    """Select the parameterization of the joint Gaussian error model.

    ``legacy_scale`` preserves the existing API and samples one
    ``log_k_<dataset>`` per dataset.  ``absolute_ratio`` samples instead the
    positive physical parameters ``error_scale_<dataset>`` and
    ``error_floor_ratio_<dataset>``; moasarc owns their log sampler charts.
    For quoted errors ``sigma_i`` and the dataset reference scale
    ``sigma_*``, the latter is

    ``sigma_eff = error_scale * sqrt((sigma_i/sigma_*)**2 + floor_ratio**2)``.

    This is exactly ``sqrt((k*sigma_i)**2 + S**2)`` with
    ``error_scale = k*sigma_*`` and ``floor_ratio = S/error_scale``.

    The likelihood depends on ``floor_ratio`` only through its square, so the
    ratio may also carry a symmetric real-line prior (``Cauchy(0, s)``, the
    extension of ``HalfCauchy(s)``).  That keeps the sampler coordinate smooth
    through a negligible floor; physical outputs use ``|floor_ratio|``.
    """

    parameterization: str = "legacy_scale"

    def __post_init__(self):
        value = str(self.parameterization)
        aliases = {
            "legacy": "legacy_scale",
            "scale": "legacy_scale",
            "absolute+ratio": "absolute_ratio",
            "absolute-ratio": "absolute_ratio",
        }
        value = aliases.get(value, value)
        if value not in {"legacy_scale", "absolute_ratio"}:
            raise ValueError(
                "photometric noise parameterization must be 'legacy_scale' "
                "or 'absolute_ratio'"
            )
        object.__setattr__(self, "parameterization", value)


@dataclass(frozen=True)
class _PhotometricNoise:
    """Residual error model used by the joint Gaussian likelihood."""

    config: PhotometricNoiseConfig = field(default_factory=PhotometricNoiseConfig)
    explicit: bool = True

    def required_parameters(self, dataset_names):
        if not self.explicit:
            return ()
        names = []
        for dataset in dataset_names:
            if self.config.parameterization == "legacy_scale":
                names.append(f"log_k_{dataset}")
            else:
                names.extend(
                    (
                        f"error_scale_{dataset}",
                        f"error_floor_ratio_{dataset}",
                    )
                )
        return tuple(names)

    def error(self, data, values):
        import jax.numpy as jnp

        if not self.explicit:
            return jnp.asarray(data.effective_flux_err, dtype=jnp.float64)

        if self.config.parameterization == "legacy_scale":
            scale = jnp.exp(values[f"log_k_{data.name}"])
            fixed = jnp.asarray(data.effective_flux_err, dtype=jnp.float64)
            return scale * fixed

        absolute_scale = values[f"error_scale_{data.name}"]
        floor_ratio = values[f"error_floor_ratio_{data.name}"]
        quoted_ratio = jnp.asarray(data.normalized_flux_err, dtype=jnp.float64)
        return absolute_scale * jnp.sqrt(quoted_ratio**2 + floor_ratio**2)

    def physical_parameters(self, data, values):
        """Return ``k`` and final-unit additive floor for one dataset.

        The absolute-ratio chart samples ``A=k*sigma_*`` and
        ``r=S/A``.  This helper keeps the conversion explicit for diagnostics
        and posterior post-processing without adding a second target term.
        """

        import jax.numpy as jnp

        if self.config.parameterization == "legacy_scale":
            scale = jnp.exp(values[f"log_k_{data.name}"])
            return {
                "k": scale * jnp.asarray(data.k, dtype=jnp.float64),
                "floor": scale
                * jnp.asarray(data.k * data.emin, dtype=jnp.float64),
            }
        absolute_scale = values[f"error_scale_{data.name}"]
        floor_ratio = values[f"error_floor_ratio_{data.name}"]
        return {
            "k": absolute_scale / data.error_reference,
            "floor": absolute_scale * jnp.abs(floor_ratio),
        }

    def metadata(self):
        if not self.explicit:
            return {"parameterization": "fixed_data_error"}
        if self.config.parameterization == "legacy_scale":
            return {
                "parameterization": "legacy_scale",
                "parameters": ("log_k",),
            }
        return {
            "parameterization": "absolute_ratio",
            "parameters": ("error_scale", "error_floor_ratio"),
            "error_scale_definition": "K * sigma_star",
            "error_floor_ratio_definition": "S / error_scale",
            "quoted_error_reference": "geometric_mean(flux_err)",
        }


__all__ = ["PhotometricNoiseConfig"]
