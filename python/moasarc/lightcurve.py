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
    """Profile or joint Gaussian likelihood for photometric datasets."""

    hmc_compatible = True

    def __init__(
        self,
        data,
        *,
        engine="auto",
        physics=None,
        numerics=None,
        likelihood="gaussian",
        base=None,
    ):
        if likelihood not in {"profile", "gaussian"}:
            raise ValueError("likelihood must be 'profile' or 'gaussian'")
        self.data = _datasets(data)
        names = tuple(dataset.name for dataset in self.data)
        if likelihood == "profile":
            if base is not None:
                raise TypeError("base is only used by joint likelihoods")
        else:
            if base is None:
                if len(names) != 1:
                    raise ValueError(
                        "joint Gaussian likelihoods require base='<dataset>'"
                    )
                base = names[0]
            if base not in names:
                raise ValueError(
                    f"base dataset {base!r} is not present; choose one of "
                    + ", ".join(names)
                )
        self.engine = engine if isinstance(engine, Engine) else Engine(engine)
        self.physics = physics or Microlensing()
        self.numerics = numerics or Numerics()
        self.likelihood = likelihood
        self.base = base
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
        if self.likelihood == "profile":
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
            "likelihood": self.likelihood,
            "base": self.base,
            "flux": "profile" if self.likelihood == "profile" else "joint",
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
            normal = design.T @ (data.weight[:, None] * design)
            rhs = design.T @ (data.weight * data.flux)
            try:
                source, blend = np.linalg.solve(normal, rhs)
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(source) and source > 0.0:
                suggestions[f"Fs_{data.name}"] = float(source)
            if np.isfinite(blend):
                suggestions[f"Fb_{data.name}"] = float(blend)
        return suggestions

    @staticmethod
    def _fitted_flux(magnification, flux, weight):
        import jax.numpy as jnp

        design = jnp.stack((magnification, jnp.ones_like(magnification)), axis=1)
        normal = design.T @ (weight[:, None] * design)
        rhs = design.T @ (weight * flux)
        coefficients = jnp.linalg.solve(normal, rhs)
        return coefficients[0], coefficients[1]

    def _prediction(self, term, values):
        import jax.numpy as jnp

        data = term.data
        time = jnp.asarray(data.time, dtype=jnp.float64)
        observed = jnp.asarray(data.flux, dtype=jnp.float64)
        error = jnp.asarray(data.effective_flux_err, dtype=jnp.float64)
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

    def predictions(self, values):
        return {
            term.data.name: self._prediction(term, values)[0]
            for term in self._terms
        }


__all__ = ["LightCurveLikelihood"]
