"""User-facing declaration, validation and inference on one resolved model."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType

import numpy as np

from .inference import FisherLaplaceResult, Inference, OptimizationResult, SVIResult
from .obs import Event, LightCurveData
from .specification import (
    Check,
    Constraint,
    Galactic,
    Observation,
    Photometry,
    System,
    resolve,
)
from .target import _with_derived


@dataclass(frozen=True, init=False, eq=False)
class Model:
    """A physical system observed through one or more likelihoods.

    Declarations can be supplied in any order after the system. All methods
    use the same resolved model and the standard moasarc inference engines.
    """

    system: System
    photometry: Photometry | None
    galactic: Galactic | None
    observations: tuple[Observation, ...]
    constraints: tuple[Constraint, ...]
    priors: Mapping
    fixed: Mapping
    engine: object
    numerics: object

    def __init__(self, system, *components, priors=None, fixed=None, engine=None, numerics=None):
        if not isinstance(system, System):
            raise TypeError("The first argument to Model must be a System")
        photometry = galactic = None
        observations = []
        constraints = []
        for part in components:
            if isinstance(part, Photometry):
                if photometry is not None:
                    raise ValueError("Combine the light curves in one Event")
                photometry = replace(part, event=deepcopy(part.event))
            elif isinstance(part, Galactic):
                if galactic is not None:
                    raise ValueError("A model can have only one Galactic prior")
                galactic = part
            elif isinstance(part, Observation):
                observations.append(part)
            elif isinstance(part, Constraint):
                constraints.append(part)
            else:
                raise TypeError(f"Unknown model component {type(part).__name__}")
        object.__setattr__(self, "system", system)
        object.__setattr__(self, "photometry", photometry)
        object.__setattr__(self, "galactic", galactic)
        object.__setattr__(self, "observations", tuple(observations))
        object.__setattr__(self, "constraints", tuple(constraints))
        object.__setattr__(self, "priors", MappingProxyType(dict(priors or {})))
        object.__setattr__(self, "fixed", MappingProxyType(dict(fixed or {})))
        object.__setattr__(self, "engine", engine)
        if isinstance(numerics, Mapping):
            numerics = MappingProxyType(dict(numerics))
        object.__setattr__(self, "numerics", numerics)

    @cached_property
    def _plan(self):
        Inference._enable_x64(True)
        return resolve(self)

    @property
    def _backend(self):
        self._plan.check.require()
        return self._plan.backend

    def requirements(self):
        """Return unresolved physical names and their consumers."""
        return dict(self._plan.check.missing)

    def check(self, start=None):
        """Check the model structure and, at a supplied start, finite density and gradients."""
        try:
            report = self._plan.check
            if start is None or not report.ok:
                return report
            target = self.compile(start)
            result = target.check_gradients()
            if not np.isfinite(result.log_density):
                return Check({}, ("Non-finite log density at start",))
            if not result.finite:
                bad = np.flatnonzero(~np.isfinite(result.gradient))
                names = ", ".join(target.coordinate_names[i] for i in bad)
                return Check({}, (f"Non-finite gradient at start for {names}",), result.log_density)
            return Check({}, (), result.log_density)
        except (ValueError, TypeError, RuntimeError, KeyError, FloatingPointError) as error:
            return Check({}, (str(error),))

    def compile(self, start=None, *, parameterization=None, jit=True):
        """Return the standard CompiledTarget, including priors and chart Jacobians."""
        if parameterization is None:
            return self._backend.compile(initial_values=start, jit=jit)
        return self._backend.compile(initial_values=start, parameterization=parameterization, jit=jit)

    def describe(self):
        """Return a JSON-compatible description of the resolved scientific model."""
        from .description import describe

        return describe(self)

    def summary(self):
        """Show the physical parameters and which observations constrain them."""
        plan = self._plan
        lines = []
        if self.photometry:
            event = self.photometry.event
            lens = self.system.lens
            lines.append(f"{event.name or 'Event'}  {lens.lens} lens  {self.photometry.flux} flux")
            lines.append("  ".join(f"{data.name} ({len(data)} epochs)" for data in event))
            if lens.parallax:
                reference = lens.resolve_reference_observer(event)
                observer = "spacecraft" if reference is not None else "Earth"
                lines.append(f"Parallax  {observer}  t_ref={lens.t_ref}")
        if self.galactic:
            lines.append(f"Galactic prior  {self.galactic.mode}")
        lines.append("Sampled  " + ", ".join(plan.backend.param_names))
        for quantity in plan.backend._quantities:
            lines.append(f"{quantity.name} <- {', '.join(quantity.inputs)}")
        for term, inputs in plan.inputs.items():
            lines.append(f"{term} <- {', '.join(inputs)}")
        if not plan.check.ok:
            lines.append(str(plan.check))
        return "\n".join(lines)

    def predict(self, values, *, times=None):
        """Solve local fluxes on the observations, then predict at any requested epochs."""
        backend = self._backend
        if not self.photometry:
            raise ValueError("predict requires photometry")
        physical = _with_derived({**values, **backend._fixed}, backend._quantities)
        predictions = backend._pending_light_curve.predictions(physical)
        if times is None:
            return predictions
        if isinstance(times, Mapping) and set(times) != set(predictions):
            raise ValueError("times must give a grid for every dataset")
        grid = Event(backend.data.name, sky=backend.data.sky)
        for data in backend.data:
            name = data.name
            physical[f"Fs_{name}"] = predictions[name].source_flux
            physical[f"Fb_{name}"] = predictions[name].blend_flux
            t = np.asarray(times[name] if isinstance(times, Mapping) else times, dtype=float)
            grid.add(
                LightCurveData(
                    t,
                    np.zeros_like(t),
                    np.ones_like(t),
                    name=name,
                    site=data.site,
                    band=data.band,
                    observatory=data.observatory,
                    limb_darkening=data.limb_darkening,
                )
            )
        return self.system.lens.predict(grid, physical, engine=backend.engine, numerics=backend.numerics)

    def _run(self, method, save, **options):
        name = "fisher_laplace" if method == "fisher" else method
        runner = getattr(self._backend.inference, name)
        if save is None:
            return runner(**options)
        from .project import Project

        if not isinstance(save, Project):
            raise TypeError("save must be a Project")
        return save._run(self, method, runner, options)

    def optimize(self, start=None, *, save=None, **options):
        """Find a local optimum of the sampler-coordinate log density."""
        return self._run("optimize", save, initial_values=start, **options)

    def fisher(self, start=None, *, save=None, **options):
        """Local Gaussian approximation in the model's sampler chart."""
        return self._run("fisher", save, initial_values=start, **options)

    def svi(self, start=None, *, save=None, **options):
        """Fit a full-rank Gaussian, optionally starting from a Fisher result."""
        if isinstance(start, FisherLaplaceResult):
            return self._run("svi", save, init=start, **options)
        return self._run("svi", save, initial_values=start, **options)

    def nuts(self, start=None, *, save=None, **options):
        """Run NUTS from physical values, an optimization result or an SVI fit.

        A physical photometric start receives local initialization even when
        sharing a compiled target. Explicit sampler geometry takes precedence.
        """
        if isinstance(start, (OptimizationResult, SVIResult)):
            return self._run("nuts", save, init=start, **options)
        target = options.get("target")
        if target is not None and start is not None:
            if not isinstance(start, Mapping):
                raise TypeError("start must contain physical values")
            unknown = set(start) - set(target.physical_names)
            if unknown:
                raise ValueError(f"Unknown start parameters: {sorted(unknown)}")
            from .hmc import NUTSConfig

            options.pop("target")
            config = options.pop("config", None)
            if config is not None and options:
                raise TypeError("provide NUTSConfig or keyword options, not both")
            if config is None:
                config = NUTSConfig(**options)
            if not isinstance(config, NUTSConfig):
                raise TypeError("config must be a NUTSConfig")
            if config.init_positions is not None:
                raise TypeError("start already supplies the initial position")
            # Sharing a chart between branches still requires a local metric at each start.
            if (
                self.photometry is not None
                and config.initialization == "auto"
                and not config._has_explicit_geometry
            ):
                config = replace(config, initialization="local")
            config = replace(config, init_positions=target.encode(start))
            return self._run("nuts", save, target=target, config=config)
        return self._run("nuts", save, init_param=start, **options)

    def smc(self, starts=None, *, save=None, **options):
        """Fit branches and combine them, or reuse same-target NUTS branch_results."""
        return self._run("smc", save, starts=starts, **options)
