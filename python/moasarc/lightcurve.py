"""Photometric likelihood components for HMC targets."""

from __future__ import annotations

import math

import numpy as np

from .model import LightCurvePrediction
from .obs import LightCurveData
from .photometry import _PhotometricNoise
from .physics import MicrolensModel


class LightCurveLikelihood:
    """Profile or joint Gaussian likelihood for photometric datasets."""

    hmc_compatible = True

    def __init__(
        self,
        data,
        *,
        engine="auto",
        microlensing=None,
        numerics=None,
        likelihood="gaussian",
        reference=None,
        _noise=None,
        curves=None,
    ):
        if likelihood not in {"profile", "gaussian"}:
            raise ValueError("likelihood must be 'profile' or 'gaussian'")
        self.microlensing = microlensing or MicrolensModel()
        self._terms = tuple(
            curves
            if curves is not None
            else self.microlensing.curves(data, engine=engine, numerics=numerics)
        )
        self.data = tuple(term.data for term in self._terms)
        names = tuple(dataset.name for dataset in self.data)
        if likelihood == "profile":
            if reference is not None:
                raise TypeError("reference is only used by joint likelihoods")
        else:
            if reference is None:
                if len(names) != 1:
                    raise ValueError(
                        "joint Gaussian likelihoods require reference='<dataset>'"
                    )
                reference = names[0]
            if reference not in names:
                raise ValueError(
                    f"reference dataset {reference!r} is not present; choose one of "
                    + ", ".join(names)
                )
        self.likelihood = likelihood
        self.reference = reference
        # A standalone/profile likelihood has no latent photometric model;
        # keep the data-level error scale fixed in that case.  Model-level
        # Joint model construction supplies the internal residual-scale
        # component; a standalone/profile likelihood keeps data errors fixed.
        self.noise = (
            _PhotometricNoise(explicit=False) if _noise is None else _noise
        )

    @property
    def selected_engines(self):
        return {term.data.name: term.curve.name for term in self._terms}

    @property
    def required_flux_parameters(self):
        if self.likelihood == "profile":
            return ()
        return tuple(
            name
            for term in self._terms
            for name in (f"Fs_{term.data.name}", f"Fb_{term.data.name}")
        )

    @property
    def required_parameters(self):
        base = ("t0", "tE", "u0", "alpha", "s", "q", "rho")
        physical = tuple(dict.fromkeys(name for term in self._terms
            for name in getattr(getattr(term.curve, 'geometry', None), 'names', base)))
        return (
            physical
            + self.required_flux_parameters
            + self.noise.required_parameters(tuple(data.name for data in self.data))
        )

    def diagnostics(self, *, reset=False):
        del reset
        return {
            "engines": self.selected_engines,
            "likelihood": self.likelihood,
            "reference": self.reference,
            "flux": "profile" if self.likelihood == "profile" else "joint",
            "noise": self.noise.metadata(),
        }

    def noise_parameters(self, values):
        """Decode sampled photometric-noise values for each dataset.

        For the ``absolute_ratio`` route the returned mapping contains
        ``k = error_scale / sigma_star`` and the final-unit additive floor
        ``S = error_scale * error_floor_ratio``.  The conversion is
        diagnostic/post-processing only; it does not add another target term.
        """

        if self.likelihood != "gaussian":
            return {}
        return {
            data.name: self.noise.physical_parameters(data, values)
            for data in self.data
        }

    def suggest_initial_values(self, values):
        """Use one profile solve to initialize a joint Gaussian target."""

        if self.likelihood != "gaussian":
            return {}
        suggestions = {}
        for term in self._terms:
            data = term.data
            magnification = np.asarray(
                term.curve.magnification(data.time, values), dtype=float
            )
            design = np.column_stack((magnification, np.ones_like(magnification)))
            error = np.asarray(self.noise.error(data, values), dtype=float)
            if (
                error.shape != data.flux.shape
                or np.any(~np.isfinite(error))
                or np.any(error <= 0.0)
            ):
                raise ValueError(
                    f"fiducial photometric errors for {data.name!r} must be finite and positive"
                )
            weighted_design = design / error[:, None]
            weighted_flux = data.flux / error
            coefficients, _residuals, rank, _singular = np.linalg.lstsq(
                weighted_design, weighted_flux, rcond=None
            )
            source, blend = coefficients
            if rank < 2:
                raise ValueError(
                    f"cannot initialize Fs/Fb for dataset {data.name!r}: "
                    "the fiducial magnification is rank deficient"
                )
            # A featureless/synthetic dataset can have its constrained optimum
            # at Fs <= 0, outside the positive source-flux chart.  In that case
            # retain the prior-derived positive start while still using the
            # fitted blend.  Informative microlensing data take the fitted path.
            if np.isfinite(source) and source > 0.0:
                suggestions[f"Fs_{data.name}"] = float(source)
            if not np.isfinite(blend):
                raise ValueError(
                    f"cannot initialize Fb_{data.name}: the conditional fit at "
                    "the requested initial model is non-finite"
                )
            suggestions[f"Fb_{data.name}"] = float(blend)
        return suggestions

    @staticmethod
    def _fitted_flux(magnification, flux, weight):
        import jax.numpy as jnp

        weight_sum = jnp.sum(weight)
        mean_magnification = jnp.sum(weight * magnification) / weight_sum
        mean_flux = jnp.sum(weight * flux) / weight_sum
        centered_magnification = magnification - mean_magnification
        variance = jnp.sum(weight * centered_magnification**2)
        covariance = jnp.sum(
            weight * centered_magnification * (flux - mean_flux)
        )
        scale = jnp.maximum(jnp.sum(weight * magnification**2), 1.0)
        identifiable = variance > jnp.finfo(variance.dtype).eps * scale
        safe_variance = jnp.where(identifiable, variance, 1.0)
        source = jnp.where(identifiable, covariance / safe_variance, 0.0)
        blend = mean_flux - source * mean_magnification
        return source, blend

    def _prediction(self, term, values):
        import jax.numpy as jnp

        data = term.data
        time = jnp.asarray(data.time, dtype=jnp.float64)
        observed = jnp.asarray(data.flux, dtype=jnp.float64)
        error = self.noise.error(data, values)
        weight = 1.0 / error**2
        mag = term.curve.magnification(time, values)
        if self.likelihood == "gaussian":
            source = values[f"Fs_{data.name}"]
            blend = values[f"Fb_{data.name}"]
        else:
            source, blend = self._fitted_flux(mag, observed, weight)
        predicted = source * mag + blend
        return LightCurvePrediction(time, mag, predicted, source, blend), observed, error

    def log_density(self, values):
        import jax.numpy as jnp

        total = jnp.asarray(0.0, dtype=jnp.float64)
        for term in self._terms:
            prediction, observed, error = self._prediction(term, values)
            residual = (observed - prediction.flux) / error
            total = total - 0.5 * jnp.sum(
                residual**2 + jnp.log(2.0 * math.pi * error**2)
            )
        return total

    def jax_residuals(self, values):
        """Return standardized photometric residuals for chi-square fitting.

        This intentionally omits prior, Jacobian, and Gaussian normalization
        terms.  It is the residual-vector contract consumed by
        ``model.inference.least_squares()``.
        """

        import jax.numpy as jnp

        residuals = []
        for term in self._terms:
            prediction, observed, error = self._prediction(term, values)
            residuals.append(jnp.ravel((observed - prediction.flux) / error))
        return jnp.concatenate(residuals)

    def predictions(self, values):
        return {
            term.data.name: self._prediction(term, values)[0]
            for term in self._terms
        }


__all__ = ["LightCurveLikelihood"]
