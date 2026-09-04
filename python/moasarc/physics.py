"""Backend-neutral microlensing physics configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Optional


#: moasarc is HMC-first, so its calibrated contour-integration target is one
#: order of magnitude tighter than a plotting backend's default.  The
#: ``hmc_repro`` PB24160 debugging established that a loose contour tolerance
#: (``0.03``, and the ``autodiff_vbm`` default ``0.01``) truncates the
#: magnification early and corrupts both ``log p`` and its gradient by
#: 3--11x; MB21333's champion driver runs ``vbm_tol = vbm_retol = 0.003``.
HMC_CONTOUR_TOL = 3e-3
HMC_CONTOUR_RELTOL = 1e-3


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

    ``tol`` and ``reltol`` are engine-neutral magnification error targets.
    The remaining flat fields tune lcbinint's internal inverse-ray machinery;
    other engines simply ignore controls they do not implement.  Keeping one
    object avoids exposing backend configuration objects in user code.
    ``None`` preserves an engine's calibrated default.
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

    def __post_init__(self):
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

    @classmethod
    def for_hmc(cls, **overrides):
        """``Numerics`` preset with moasarc's HMC contour-tolerance defaults.

        Equivalent to :class:`Numerics` with ``tol``/``reltol`` pinned to
        :data:`HMC_CONTOUR_TOL`/:data:`HMC_CONTOUR_RELTOL`; keyword overrides
        win.  The plain constructor leaves ``tol=None`` (the backend default);
        the joint-likelihood compile path applies these same values through
        :meth:`hardened_for_hmc`.
        """

        base = {"tol": HMC_CONTOUR_TOL, "reltol": HMC_CONTOUR_RELTOL}
        base.update(overrides)
        return cls(**base)

    def hardened_for_hmc(self):
        """Return a copy with unset contour tolerances filled for HMC use.

        Only ``None`` fields are populated, so an explicit user tolerance is
        always preserved.  ``None`` means "let moasarc choose", and for an
        HMC-first library that choice is :data:`HMC_CONTOUR_TOL`, not the
        backend's looser plotting default.
        """

        if self.tol is not None and self.reltol is not None:
            return self
        return replace(
            self,
            tol=HMC_CONTOUR_TOL if self.tol is None else self.tol,
            reltol=HMC_CONTOUR_RELTOL if self.reltol is None else self.reltol,
        )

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

    def __post_init__(self):
        if self.lens not in {"binary", "triple"}:
            raise ValueError("lens must be 'binary' or 'triple'")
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
        if self.orbital_motion != "static" and not self.parallax:
            raise ValueError(
                "orbital_motion requires parallax=True: moasarc's lens-orbital-"
                "motion chart anchors the orbital rate to a physical Keplerian "
                "scale derived from theta_star, rho, and the parallax vector "
                "(piEN, piEE) -- LOM is never sampled as bare kinematic rates"
            )
        if self.orbital_motion == "kepler":
            raise NotImplementedError(
                "orbital_motion='kepler' is not yet supported: the eccentric "
                "q-chart (e1, e2) has not been ported from the MB21333 "
                "reference driver; use orbital_motion='circular'"
            )

    def curves(self, data, *, engine="auto", numerics=None):
        """Build one frozen magnification curve for each observed dataset."""

        from .engines import Engine
        from .obs import Event

        sky = data.sky if isinstance(data, Event) else None
        datasets = _datasets(data)
        selected = engine if isinstance(engine, Engine) else Engine(engine)
        numerics = numerics or Numerics()
        return tuple(
            _MicrolensingDataset(
                dataset,
                selected.curve(
                    limb_darkening=dataset.limb_darkening or LimbDarkening.none(),
                    microlensing=self,
                    numerics=numerics,
                    sky=sky,
                ),
            )
            for dataset in datasets
        )

    def predict(self, data, values, *, engine="auto", numerics=None, curves=None):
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
            magnification = term.curve.magnification(dataset.time, values)
            source = values.get(f"Fs_{dataset.name}")
            blend = values.get(f"Fb_{dataset.name}")
            flux = None
            if source is not None and blend is not None:
                flux = source * magnification + blend
            predictions[dataset.name] = LightCurvePrediction(
                dataset.time, magnification, flux, source, blend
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


__all__ = [
    "HMC_CONTOUR_RELTOL",
    "HMC_CONTOUR_TOL",
    "LimbDarkening",
    "MicrolensModel",
    "Numerics",
]
