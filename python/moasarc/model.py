"""Physical model declarations for moasarc's HMC compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvaluationContext:
    """Named deterministic values emitted by a functional model component."""

    values: dict[str, Any]
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LightCurvePrediction:
    time: Any
    magnification: Any
    flux: Any
    source_flux: Any
    blend_flux: Any


@dataclass(frozen=True)
class _Parameter:
    name: str
    prior: Any


class _CallableTerm:
    def __init__(self, fn, *, priority, label):
        if not callable(fn):
            raise TypeError(f"{label} must be callable")
        self.fn = fn
        self.priority = int(priority)
        self.label = str(label)


class _ObjectTerm:
    def __init__(self, component, *, priority, label=None):
        self.component = component
        self.priority = int(priority)
        self.label = str(label or type(component).__name__)


class Model:
    """A physical-space model compiled into moasarc-managed HMC charts.

    Users register ordinary physical parameters and JAX-compatible model
    terms.  Scalar support transforms and supported coupled microlensing
    parameterizations are selected at compile/run time by moasarc.
    """

    def __init__(
        self,
        engine=None,
        *,
        light_curve=None,
        event=None,
        data=None,
        event_or_data=None,
        physics=None,
        numerics=None,
    ):
        from .engines import Engine
        from .obs import Event
        from .physics import Microlensing, Numerics

        if event_or_data is not None:
            if event is not None or data is not None:
                raise TypeError("event_or_data cannot be combined with event or data")
            supplied = event_or_data
        else:
            choices = [item for item in (event, data) if item is not None]
            if len(choices) > 1:
                raise TypeError("provide only one of event or data")
            supplied = choices[0] if choices else None
        if engine is not None and light_curve is not None:
            raise TypeError("provide engine or light_curve, not both")
        if physics is not None and not isinstance(physics, Microlensing):
            raise TypeError("physics must be a moasarc.Microlensing instance")
        if numerics is not None and not isinstance(numerics, Numerics):
            raise TypeError("numerics must be a moasarc.Numerics instance")

        self.event = supplied if isinstance(supplied, Event) else None
        self.data = supplied
        self.physics = physics or Microlensing()
        self.numerics = numerics or Numerics()
        self.engine = engine if isinstance(engine, Engine) else Engine(engine or "auto")
        self.engine_name = self.engine.name
        self._pending_light_curve = (
            light_curve if light_curve is not None
            else (None if engine is None or isinstance(engine, (str, Engine)) else engine)
        )
        self._parameters: list[_Parameter] = []
        self._fixed: dict[str, Any] = {}
        self._guards = []
        self._terms = []
        # Kept empty so stale integrations fail explicitly in CompiledTarget.
        self._reparams = []

    @property
    def magnification_engine(self):
        return self._pending_light_curve or self.engine

    def engine_diagnostics(self, *, reset=False):
        component = self._pending_light_curve
        diagnostics = getattr(component, "diagnostics", None)
        return {} if diagnostics is None else diagnostics(reset=reset)

    @property
    def dataset_names(self):
        if self.data is None:
            return []
        if self.event is not None:
            return [dataset.name for dataset in self.event]
        if hasattr(self.data, "name"):
            return [str(self.data.name)]
        try:
            return [str(item.name) for item in self.data]
        except TypeError:
            return []

    def param(self, name, prior, *, transform=None):
        name = str(name)
        if prior is None:
            raise ValueError(f"model.param({name!r}) requires an explicit prior")
        if transform is not None:
            raise TypeError(
                "parameter transforms are managed by moasarc's HMC "
                "parameterization; declare the physical parameter only"
            )
        if name == "flux_all":
            if not self.dataset_names:
                raise RuntimeError("flux_all requires configured datasets")
            for dataset_name in self.dataset_names:
                self.param(f"Fs_{dataset_name}", prior)
                self.param(f"Fb_{dataset_name}", prior)
            return self
        if name in self._fixed or any(item.name == name for item in self._parameters):
            raise ValueError(f"duplicate parameter {name!r}")
        if not hasattr(prior, "bounds") or not hasattr(prior, "jax_log_prob"):
            raise TypeError("prior must implement bounds() and jax_log_prob()")
        self._parameters.append(_Parameter(name, prior))
        return self

    def fixed(self, name, value):
        name = str(name)
        if any(item.name == name for item in self._parameters):
            raise ValueError(f"sampled parameter {name!r} cannot also be fixed")
        self._fixed[name] = value
        return self

    def reparam(self, _targets):
        raise AttributeError(
            "Model.reparam() was removed: moasarc owns the supported HMC "
            "charts. Select parallax/orbit options through ParameterizationConfig."
        )

    def guard(self, fn):
        if not callable(fn):
            raise TypeError("guard must be callable")
        self._guards.append(fn)
        return fn

    def prior(self, fn=None, *, priority=10):
        if fn is None:
            return lambda decorated: self.prior(decorated, priority=priority)
        self._terms.append(_CallableTerm(fn, priority=priority, label="prior"))
        return fn

    def likelihood(self, arg=None, *, priority=100, **options):
        if arg is None:
            return lambda decorated: self.likelihood(decorated, priority=priority)
        if isinstance(arg, str):
            if self.data is None:
                raise RuntimeError("named light-curve likelihoods require model data")
            if self._pending_light_curve is not None:
                factory = getattr(self._pending_light_curve, "likelihood", None)
                if factory is None:
                    raise TypeError(
                        "the configured light_curve does not provide likelihood()"
                    )
                built = factory(distribution=arg, data=self.data, **options)
            else:
                from .lightcurve import LightCurveLikelihood

                built = LightCurveLikelihood(
                    self.data,
                    engine=self.engine,
                    physics=self.physics,
                    numerics=self.numerics,
                    distribution=arg,
                    **options,
                )
                self._pending_light_curve = built
            self._terms.append(
                _ObjectTerm(built, priority=priority, label="light_curve_likelihood")
            )
            return built
        if callable(arg):
            self._terms.append(_CallableTerm(arg, priority=priority, label="likelihood"))
            return arg
        return self.add_engine(arg, priority=priority)

    def add_engine(self, component, *, priority=100):
        self._terms.append(_ObjectTerm(component, priority=priority))
        return component

    @property
    def param_names(self):
        return [item.name for item in self._parameters]

    def n_params(self):
        return len(self._parameters)

    @property
    def dimension(self):
        return self.n_params()

    def compile(
        self,
        *,
        parameterization="auto",
        conditional_parallax=None,
        initial_values=None,
        jit=True,
    ):
        from .target import CompiledTarget

        return CompiledTarget(
            self,
            parameterization=parameterization,
            conditional_parallax=conditional_parallax,
            initial_values=initial_values,
            jit=jit,
        )

    def nuts(self, config=None, **options):
        from .hmc import NUTS

        return NUTS(self, config=config, **options).run()

    sample = nuts


__all__ = ["EvaluationContext", "LightCurvePrediction", "Model"]
