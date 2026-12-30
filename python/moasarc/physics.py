"""Backend-neutral microlensing physics configuration."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import math
from typing import Any, Optional

from .obs import Site


@dataclass(frozen=True)
class LimbDarkening:
    c: float = 0.0
    d: float = 0.0

    def __post_init__(self):
        if not (math.isfinite(self.c) and math.isfinite(self.d)):
            raise ValueError("limb-darkening coefficients must be finite")

    @classmethod
    def none(cls):
        return cls()

    @classmethod
    def linear(cls, gamma):
        return cls(float(gamma), 0.0)

    @classmethod
    def square_root(cls, c, d):
        """Two-coefficient ``1-c(1-mu)-d(1-sqrt(mu))`` profile."""
        return cls(float(c), float(d))


@dataclass(frozen=True)
class Numerics:
    """Numerical accuracy and finite-source controls for built-in engines.

    Ordinary finite/point evaluation uses the explicit whole-curve batch
    route. ``tol``, ``reltol`` and ``grad_tol`` configure its error targets;
    ``strict`` and ``warn_on_uncertified`` default to False when unset.
    ``execution='auto'`` retains the legacy route only for explicitly requested
    legacy inverse-ray controls; adaptive VBM routing remains a differentiable
    batch target. ``batch`` rejects those legacy-only controls; ``legacy``
    explicitly selects compatibility behavior. The
    explicit ``prepared`` (alias ``warmup``) route calibrates an engine-owned
    fixed execution plan at compile time; unsupported plans report a no-op or
    fallback without changing the numerical target. Conflicting settings are
    rejected instead of silently ignored. An advanced ``evaluation_plan`` owns
    its mask and must agree with other supplied fields.
    """

    tol: Optional[float] = None
    reltol: Optional[float] = None
    grad_tol: Optional[float] = None
    finite_source: str = "finite"
    source_bins: Optional[int | str] = None
    caustic_bins: Optional[int] = None
    grid_ratio: Optional[float] = None
    inverse_ray_grid: Optional[str] = None
    adaptive_hex_threshold: Optional[float] = None
    point_source_threshold: Optional[float] = None
    hexadecapole_threshold: Optional[float] = None
    polar_source_bins: Optional[int] = None
    polar_grid_ratio: Optional[float] = None
    max_source_bins: Optional[int] = None
    # Advanced fixed-plan override; ordinary users configure the flat fields.
    evaluation_plan: Any = None
    execution: str = "auto"
    strict: Optional[bool] = None
    warn_on_uncertified: Optional[bool] = None
    warn_on_preparation_drift: bool = False

    def __post_init__(self):
        if self.execution == "warmup":
            object.__setattr__(self, "execution", "prepared")
        if self.execution not in {"auto", "batch", "prepared", "legacy"}:
            raise ValueError(
                "execution must be 'auto', 'batch', 'prepared', or 'legacy'"
            )
        if self.evaluation_plan is not None:
            from .engines import EvaluationPlan
            object.__setattr__(self, "evaluation_plan", EvaluationPlan.coerce(self.evaluation_plan))
        for name in ("strict", "warn_on_uncertified"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool or None")
        if not isinstance(self.warn_on_preparation_drift, bool):
            raise TypeError("warn_on_preparation_drift must be bool")
        for name in ("tol", "reltol", "grad_tol"):
            value = getattr(self, name)
            if value is not None and (
                not math.isfinite(float(value)) or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.finite_source not in {"finite", "adaptive", "point"}:
            raise ValueError(
                "finite_source must be 'finite', 'adaptive', or 'point'"
            )
        for name in ("source_bins", "caustic_bins", "polar_source_bins", "max_source_bins"):
            value = getattr(self, name)
            if value is None:
                continue
            if name == "source_bins" and value == "auto":
                continue
            if isinstance(value, bool) or int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer" +
                    (" or 'auto'" if name == "source_bins" else ""))
        for name in (
            "grid_ratio", "adaptive_hex_threshold", "point_source_threshold",
            "hexadecapole_threshold", "polar_grid_ratio",
        ):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.inverse_ray_grid is not None and self.inverse_ray_grid not in {
            "cartesian", "polar", "auto"
        }:
            raise ValueError("inverse_ray_grid must be 'cartesian', 'polar', or 'auto'")

    def _engine_options(self):
        """Private adapter payload; omit unset fields to retain native defaults."""
        return {
            name: value for name, value in {
                "tol": self.tol,
                "reltol": self.reltol,
                "source_bins": self.source_bins,
                "caustic_bins": self.caustic_bins,
                "grid_ratio": self.grid_ratio,
                "inverse_ray_grid": self.inverse_ray_grid,
                "adaptive_hex_threshold": self.adaptive_hex_threshold,
                "point_source_threshold": self.point_source_threshold,
                "hexadecapole_threshold": self.hexadecapole_threshold,
                "polar_source_bins": self.polar_source_bins,
                "polar_grid_ratio": self.polar_grid_ratio,
                "max_source_bins": self.max_source_bins,
            }.items() if value is not None
        }


@dataclass(frozen=True)
class MicrolensModel:
    """Physical microlensing model and its deterministic curve evaluation.

    Numerical parameter values (piEN/piEE, orbital coefficients, xallarap
    coefficients, and lens parameters) remain ordinary
    :class:`~moasarc.BayesModel` parameters.

    The one object owns the lens/source configuration and all higher-order
    effect switches. Its curve and prediction methods are used both by
    plotting code and by the Bayesian likelihood.
    """

    lens: str = "binary"
    source: str = "single"
    parallax: bool = False
    terrestrial: bool = False
    orbital_motion: str = "static"
    xallarap: str = "none"
    t_ref: Optional[float] = None
    reference_observer: str | Site = "auto"
    source_orbit_coordinates: str = "xallarap"

    def __post_init__(self):
        if self.lens not in {"single", "binary", "triple"}:
            raise ValueError("lens must be 'single', 'binary' or 'triple'")
        if self.lens == "single" and self.orbital_motion != "static":
            raise ValueError("a single lens has no lens orbit")
        if self.source_orbit_coordinates != "xallarap" and not (
            self.source_orbit_coordinates == "trajectory_offset"
            and self.source == "binary" and self.xallarap in {"circular_velocity", "kepler_velocity"}
        ):
            raise ValueError("trajectory_offset requires two sources and velocity Xallarap")
        if self.source not in {"single", "binary"}:
            raise ValueError("source must be 'single' or 'binary'")
        if self.orbital_motion not in {"static", "circular", "kepler"}:
            raise ValueError("invalid orbital_motion mode")
        if self.xallarap not in {
            "none",
            "orbital_elements",
            "circular_elements",
            "circular_velocity",
            "kepler_velocity",
        }:
            raise ValueError("invalid xallarap mode")
        if self.t_ref is not None and not math.isfinite(float(self.t_ref)):
            raise ValueError("t_ref must be finite")
        if self.terrestrial and not self.parallax:
            raise ValueError("terrestrial parallax requires parallax=True")
        if (
            self.parallax
            or self.orbital_motion != "static"
            or self.xallarap != "none"
        ) and self.t_ref is None:
            raise ValueError("parallax/orbital motion/xallarap requires t_ref")

    def resolve_reference_observer(self, datasets):
        """Use the common spacecraft when all observed datasets share its orbit."""
        import numpy as np

        choice = self.reference_observer
        if isinstance(choice, Site):
            if choice.kind != "space":
                raise ValueError("explicit reference Site must be a spacecraft")
            return choice
        if choice == "earth":
            return None
        if choice != "auto":
            raise ValueError("reference_observer must be 'auto', 'earth' or a spacecraft Site")
        sites = [d.site for d in datasets]
        if sites and all(site is not None and site.kind == "space" for site in sites):
            first = sites[0]
            if all(site is first or np.array_equal(site.table, first.table) for site in sites):
                return first
        return None

    def reference_velocity(self, event):
        """Projected parallax reference velocity along north and east in AU/yr."""
        from ._geometry import parallax_reference_velocity

        if not self.parallax or getattr(event, "sky", None) is None:
            raise ValueError("reference velocity requires parallax and Event.sky")
        observer = self.resolve_reference_observer(_datasets(event))
        return parallax_reference_velocity(observer, self.t_ref, event.sky.ra_deg, event.sky.dec_deg)

    def curves(self, data, *, engine="auto", numerics=None):
        """Build one frozen magnification curve for each observed dataset."""

        from .engines import Engine
        from ._geometry import PreparedGeometry

        datasets = _datasets(data)
        selected = engine if isinstance(engine, Engine) else Engine(engine)
        configurations = _dataset_numerics(datasets, numerics)
        reference = self.resolve_reference_observer(datasets) if self.parallax else None
        prepared = {}
        terms = []
        for dataset in datasets:
            profile = dataset.limb_darkening or LimbDarkening.none()
            controls = configurations[dataset.name]
            key = (profile, controls, dataset.name if self.parallax else None)
            curve = prepared.get(key)
            if curve is None:
                curve = selected.curve(limb_darkening=profile, microlensing=self,
                                       numerics=controls,
                                       _geometry=PreparedGeometry(self, times=dataset.time,
                                           point=controls.finite_source == "point",
                                           sky=getattr(data, 'sky', None), site=dataset.site,
                                           reference_observer=reference))
                # Batch adapters are immutable apart from JAX's compilation
                # cache. Do not share stateful legacy curve instances.
                if hasattr(curve, "configuration"):
                    prepared[key] = curve
            terms.append(_MicrolensingDataset(dataset, curve))
        return tuple(terms)

    def predict(self, data, values, *, engine="auto", numerics=None, curves=None, diagnostics=False):
        """Return deterministic predictions for the supplied physical values."""

        from .model import LightCurvePrediction

        terms = tuple(
            curves
            if curves is not None
            else self.curves(data, engine=engine, numerics=numerics)
        )
        predictions = {}
        for term in terms:
            dataset = term.data
            report = None
            if diagnostics:
                if not hasattr(term.curve, "evaluate_with_diagnostics"):
                    raise NotImplementedError("numerical diagnostics require execution='batch'")
                magnification, report = term.curve.evaluate_with_diagnostics(dataset.time, values)
            else:
                magnification = term.curve.magnification(dataset.time, values)
            source = values.get(f"Fs_{dataset.name}")
            blend = values.get(f"Fb_{dataset.name}")
            flux = None
            if source is not None and blend is not None:
                flux = source * magnification + blend
            predictions[dataset.name] = LightCurvePrediction(
                dataset.time, magnification, flux, source, blend, report
            )
        return predictions

    def diagnostics(self, data, *, engine="auto"):
        """Report dataset-local backend selection without evaluating a curve."""

        from .engines import Engine

        selected = engine if isinstance(engine, Engine) else Engine(engine)
        return {
            "engines": {
                dataset.name: selected.resolve(
                    dataset.limb_darkening or LimbDarkening.none()
                )
                for dataset in _datasets(data)
            }
        }


@dataclass(frozen=True)
class _MicrolensingDataset:
    data: Any
    curve: Any


def _dataset_numerics(datasets, numerics):
    """Use the same dataset controls for parameter resolution and evaluation."""
    if isinstance(numerics, Mapping):
        expected = {dataset.name for dataset in datasets}
        if set(numerics) != expected:
            raise ValueError(f"numerics keys must match dataset names: {sorted(expected)}")
        if any(not isinstance(value, Numerics) for value in numerics.values()):
            raise TypeError("each dataset numerics must be a Numerics instance")
        configurations = dict(numerics)
    else:
        numerics = Numerics() if numerics is None else numerics
        if not isinstance(numerics, Numerics):
            raise TypeError("numerics must be Numerics or a dataset-name mapping")
        configurations = {dataset.name: numerics for dataset in datasets}
    return configurations


def _datasets(data):
    from .obs import Event, LightCurveData

    if isinstance(data, LightCurveData):
        result = (data,)
    elif isinstance(data, Event):
        result = tuple(data)
    else:
        try:
            result = tuple(data)
        except TypeError as error:
            raise TypeError(
                "data must be LightCurveData, Event, or an iterable"
            ) from error
    if not result:
        raise ValueError("a microlensing model requires at least one dataset")
    if any(not isinstance(item, LightCurveData) for item in result):
        raise TypeError("all datasets must be moasarc.LightCurveData")
    names = [item.name for item in result]
    if len(names) != len(set(names)):
        raise ValueError("dataset names must be unique")
    return result


__all__ = ["LimbDarkening", "MicrolensModel", "Numerics"]
