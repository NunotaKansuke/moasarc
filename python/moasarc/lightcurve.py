"""Photometric likelihood components for HMC targets."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .engines import Engine
from .model import LightCurvePrediction
from .obs import Event, LightCurveData
from .physics import LimbDarkening, Microlensing, Numerics


def _datasets(data):
    if isinstance(data, LightCurveData):
        result = (data,)
    elif isinstance(data, Event):
        result = tuple(data)
    else:
        try:
            result = tuple(data)
        except TypeError as error:
            raise TypeError("data must be LightCurveData, Event, or an iterable") from error
    if not result:
        raise ValueError("a light-curve likelihood requires at least one dataset")
    if any(not isinstance(item, LightCurveData) for item in result):
        raise TypeError("all light-curve datasets must be moasarc.LightCurveData")
    names = [item.name for item in result]
    if len(names) != len(set(names)):
        raise ValueError("light-curve dataset names must be unique")
    return result


@dataclass(frozen=True)
class _DatasetTerm:
    data: LightCurveData
    curve: object


class LightCurveLikelihood:
    """Gaussian likelihood over one or more photometric datasets.

    Fluxes can be sampled explicitly (``sample``), solved by weighted least
    squares at every model evaluation (``fit``), or analytically integrated
    under an improper flat prior (``marginalize``).
    """

    hmc_compatible = True

    def __init__(
        self,
        data,
        *,
        engine="auto",
        physics=None,
        numerics=None,
        distribution="gaussian",
        flux="sample",
    ):
        if distribution != "gaussian":
            raise NotImplementedError("only distribution='gaussian' is implemented")
        if flux not in {"sample", "fit", "marginalize"}:
            raise ValueError("flux must be 'sample', 'fit', or 'marginalize'")
        self.data = _datasets(data)
        self.engine = engine if isinstance(engine, Engine) else Engine(engine)
        self.physics = physics or Microlensing()
        self.numerics = numerics or Numerics()
        self.distribution = distribution
        self.flux = flux
        terms = []
        for dataset in self.data:
            profile = dataset.limb_darkening or LimbDarkening.none()
            terms.append(
                _DatasetTerm(
                    dataset,
                    self.engine.curve(
                        limb_darkening=profile,
                        physics=self.physics,
                        numerics=self.numerics,
                    ),
                )
            )
        self._terms = tuple(terms)

    @property
    def selected_engines(self):
        return {term.data.name: term.curve.name for term in self._terms}

    @property
    def required_flux_parameters(self):
        if self.flux != "sample":
            return ()
        return tuple(
            name
            for term in self._terms
            for name in (f"Fs_{term.data.name}", f"Fb_{term.data.name}")
        )

    @property
    def required_parameters(self):
        physical = ("t0", "tE", "u0", "alpha", "s", "q", "rho")
        return physical + self.required_flux_parameters

    def diagnostics(self, *, reset=False):
        del reset
        return {
            "engines": self.selected_engines,
            "distribution": self.distribution,
            "flux": self.flux,
        }

    @staticmethod
    def _fitted_flux(magnification, flux, weight):
        import jax.numpy as jnp

        design = jnp.stack((magnification, jnp.ones_like(magnification)), axis=1)
        normal = design.T @ (weight[:, None] * design)
        rhs = design.T @ (weight * flux)
        coefficients = jnp.linalg.solve(normal, rhs)
        return coefficients[0], coefficients[1], normal

    def _prediction(self, term, values):
        import jax.numpy as jnp

        data = term.data
        time = jnp.asarray(data.time, dtype=jnp.float64)
        observed = jnp.asarray(data.flux, dtype=jnp.float64)
        error = jnp.asarray(data.effective_flux_err, dtype=jnp.float64)
        weight = 1.0 / error**2
        mag = term.curve.magnification(time, values)
        if self.flux == "sample":
            source = values[f"Fs_{data.name}"]
            blend = values[f"Fb_{data.name}"]
            normal = None
        else:
            source, blend, normal = self._fitted_flux(mag, observed, weight)
        predicted = source * mag + blend
        return LightCurvePrediction(time, mag, predicted, source, blend), observed, error, normal

    def log_density(self, values):
        import jax.numpy as jnp

        total = jnp.asarray(0.0, dtype=jnp.float64)
        for term in self._terms:
            prediction, observed, error, normal = self._prediction(term, values)
            residual = (observed - prediction.flux) / error
            total = total - 0.5 * jnp.sum(
                residual**2 + jnp.log(2.0 * math.pi * error**2)
            )
            if self.flux == "marginalize":
                sign, logdet = jnp.linalg.slogdet(normal)
                total = total + math.log(2.0 * math.pi) - 0.5 * logdet
                total = jnp.where(sign > 0.0, total, -jnp.inf)
        return total

    def predictions(self, values):
        return {
            term.data.name: self._prediction(term, values)[0]
            for term in self._terms
        }


__all__ = ["LightCurveLikelihood"]
