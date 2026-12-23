"""Declarative inputs to a microlensing model. No sampling or file I/O here."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

import numpy as np

from ._geometry import geometry_parameters
from .model import BayesModel
from .obs import Event
from .physics import MicrolensModel
from .priors import Prior, Uniform


def _names(names):
    if isinstance(names, str):
        raise TypeError("use a sequence of names, e.g. ('tE',)")
    names = tuple(names)
    if any(not isinstance(s, str) or not s for s in names) or len(set(names)) != len(names):
        raise ValueError("names must be unique, nonempty strings")
    return names


@dataclass(frozen=True)
class Derived:
    """A deterministic scalar. The function receives the named inputs in order."""

    name: str
    inputs: tuple[str, ...]
    function: Callable
    unit: str = ""

    def __post_init__(self):
        _names((self.name,))
        object.__setattr__(self, "inputs", _names(self.inputs))
        if not callable(self.function):
            raise TypeError("a derived quantity needs a callable")

    def evaluate(self, values):
        value = self.function(*(values[k] for k in self.inputs))
        if np.ndim(value):
            raise ValueError(f"{self.name} must be scalar")
        return value


@dataclass(frozen=True)
class _FluxRelation:
    """Give a plain function a flux mapping regardless of its argument name."""

    function: Callable

    def log_center_and_sigma(self, source_flux):
        return self.function(source_flux)


@dataclass(frozen=True)
class System:
    """Shared trajectory, optional angular-radius relation and physical predictions."""

    lens: MicrolensModel = field(default_factory=MicrolensModel)
    theta_star: object | None = None
    derived: tuple[Derived, ...] = ()

    def __post_init__(self):
        if not isinstance(self.lens, MicrolensModel):
            raise TypeError("System.lens must be a MicrolensModel")
        object.__setattr__(self, "derived", tuple(self.derived))
        if not all(isinstance(q, Derived) for q in self.derived):
            raise TypeError("System.derived must contain Derived quantities")


@dataclass(frozen=True)
class Isotropic:
    """Uniform parallax magnitude and a uniform direction on the circle."""

    amplitude: Uniform

    def __post_init__(self):
        if not isinstance(self.amplitude, Uniform) or self.amplitude.lower < 0:
            raise ValueError("Isotropic requires Uniform(lower, upper) with lower >= 0")


@dataclass(frozen=True)
class Photometry:
    """Gaussian observations with reported errors and a specified flux treatment.

    With profile fluxes, a source-prior mapping retains just those source
    fluxes in the posterior. Other linear coefficients are profiled.
    With joint fluxes, source and blend require explicit priors (or joint CMD
    ownership for the source). log_scale=0 keeps the reported errors fixed.
    """

    event: Event
    flux: str = "profile"
    reference: str | None = None
    source: Mapping[str, Prior] | Prior | None = None
    blend: Mapping[str, Prior] | Prior | None = None
    log_scale: Mapping | Prior | float = 0.0

    def __post_init__(self):
        if not isinstance(self.event, Event) or not len(self.event):
            raise ValueError("Photometry needs an Event with at least one dataset")
        if self.flux not in ("profile", "joint"):
            raise ValueError("flux must be 'profile' or 'joint'")
        if self.flux == "profile" and (
            self.reference is not None or self.blend is not None or self.log_scale != 0.0
        ):
            raise ValueError("profile fits the blends and uses fixed errors without a reference")
        for key in ("source", "blend", "log_scale"):
            value = getattr(self, key)
            if isinstance(value, Mapping):
                object.__setattr__(self, key, MappingProxyType(dict(value)))


@dataclass(frozen=True)
class Galactic:
    """One gapmoe model or prepared provider, with explicit source measure."""

    galaxy: object
    mode: str
    calibrations: Mapping | None = None

    def __post_init__(self):
        if self.mode not in ("joint_cmd", "conditional"):
            raise ValueError("mode must be 'joint_cmd' or 'conditional'")
        if self.calibrations is not None:
            object.__setattr__(self, "calibrations", MappingProxyType(dict(self.calibrations)))


@dataclass(frozen=True)
class Observation:
    """A named scalar JAX log likelihood on physical quantities.

    Inputs are passed positionally. data_ids identify the original datasets
    so a second use of the same measurements can be detected.
    """

    name: str
    inputs: tuple[str, ...]
    log_likelihood: Callable
    data_ids: tuple[str, ...] = ()

    def __post_init__(self):
        _names((self.name,))
        object.__setattr__(self, "inputs", _names(self.inputs))
        object.__setattr__(self, "data_ids", _names(self.data_ids))
        if not callable(self.log_likelihood):
            raise TypeError("log_likelihood must be callable")

    @property
    def required_parameters(self):
        return self.inputs

    def jax_log_likelihood(self, values):
        result = self.log_likelihood(*(values[k] for k in self.inputs))
        if np.ndim(result):
            raise ValueError(f"{self.name} must return a scalar log likelihood")
        return result


@dataclass(frozen=True)
class Constraint:
    """A joint support restriction evaluated before expensive likelihoods."""

    name: str
    inputs: tuple[str, ...]
    predicate: Callable

    def __post_init__(self):
        _names((self.name,))
        object.__setattr__(self, "inputs", _names(self.inputs))
        if not callable(self.predicate):
            raise TypeError("predicate must be callable")

    def test(self, values):
        import jax.numpy as jnp

        result = jnp.asarray(self.predicate(*(values[k] for k in self.inputs)))
        if result.shape or result.dtype != jnp.bool_:
            raise TypeError(f"{self.name} must return a scalar boolean")
        return result


@dataclass(frozen=True)
class Check:
    """Structural validation and optional numerical diagnostics at one point."""

    missing: Mapping[str, tuple[str, ...]]
    errors: tuple[str, ...]
    log_density: float | None = None
    max_gradient_error: float | None = None

    @property
    def ok(self):
        return not self.errors and not self.missing

    def __str__(self):
        problems = [
            *self.errors,
            *(f"Missing {k} required by {', '.join(v)}" for k, v in self.missing.items()),
        ]
        if problems:
            return "\n".join(problems)
        if self.log_density is None:
            return "Model structure OK"
        if self.max_gradient_error is None:
            return f"Model structure OK, log density {self.log_density:.8g}, finite AD gradient"
        return (
            f"Model structure OK, log density {self.log_density:.8g}, "
            f"maximum scaled gradient error {self.max_gradient_error:.3g}"
        )

    def require(self):
        if not self.ok:
            raise ValueError(str(self))


@dataclass
class _Plan:
    """One resolved set of dependencies for checking, rendering and lowering."""

    backend: BayesModel
    inputs: dict[str, tuple[str, ...]]
    owners: dict[str, str]
    data_ids: dict[str, tuple[str, ...]]
    shared: tuple[str, ...]
    check: Check


def _per_dataset(value, names):
    if isinstance(value, Mapping):
        unknown = set(value) - set(names)
        if unknown:
            raise ValueError(f"unknown photometry datasets: {sorted(unknown)}")
        return value
    return {} if value is None else dict.fromkeys(names, value)


def resolve(spec):
    """Resolve producers and consumers without executing a sampler or JIT."""
    phot = spec.photometry
    galaxy = spec.galactic
    system = spec.system
    event = phot.event if phot else None
    backend = BayesModel(
        event=event, microlensing=system.lens, engine=spec.engine, numerics=spec.numerics
    )
    errors, owners, inputs, data_ids = [], {}, {}, {}
    shared = ()
    joint = phot is not None and phot.flux == "joint"

    def claim(key, producer):
        _names((key,))
        if key in owners:
            errors.append(f"Conflicting definitions for {key} from {owners[key]} and {producer}")
            return False
        owners[key] = producer
        return True

    def declare(key, prior):
        if not isinstance(prior, Prior):
            errors.append(f"{key} needs a prior distribution. Use fixed for constants")
        elif claim(key, "prior"):
            backend.prior(key, prior)

    def fix(key, value):
        if not np.isscalar(value) or not np.isfinite(float(value)):
            errors.append(f"{key} needs a finite fixed value")
        elif claim(key, "fixed"):
            backend.fixed(key, float(value))

    if phot:
        names = tuple(data.name for data in event)
        data_ids["photometry"] = names
        geo = geometry_parameters(system.lens)
        if system.lens.parallax and event.sky is None:
            errors.append("Parallax requires Event.sky")
        source = _per_dataset(phot.source, names)
        if joint:
            reference = phot.reference or (names[0] if len(names) == 1 else None)
            if reference not in names:
                raise ValueError("joint photometry requires a reference dataset")
            backend.photometry(reference=reference)
            fluxes = tuple(f"{key}_{name}" for name in names for key in ("Fs", "Fb", "log_k"))
        else:
            shared = tuple(source)
            fluxes = tuple(f"Fs_{k}" for k in shared)
        inputs["photometry"] = geo + fluxes

    if (galaxy or system.theta_star is not None) and not joint:
        errors.append("Galactic and stellar radius terms require joint photometry")
    if joint and system.theta_star is not None:
        relation = system.theta_star
        if callable(relation) and not (
            hasattr(relation, "log_center_and_sigma") or hasattr(relation, "log_radius_density")
        ):
            relation = _FluxRelation(relation)
        backend.theta_star(relation)
        claim("theta_star", "stellar")
        inputs["stellar"] = ("theta_star", *(f"Fs_{name}" for name in names))
    if joint and galaxy:
        provider = galaxy.galaxy
        raw = callable(getattr(provider, "moasarc_prior", None))
        if not raw and galaxy.calibrations is not None:
            raise ValueError("a prepared provider already defines the calibrations")
        backend.galactic_prior(
            provider,
            source_photometry=galaxy.mode if raw else None,
            source_from_provider=system.theta_star is None,
            calibrations=galaxy.calibrations,
        )
        term = backend._galactic_prior_term
        if term.mode != galaxy.mode:
            errors.append(f"provider mode {term.mode} conflicts with {galaxy.mode}")
        inputs["galactic"] = tuple(term.required_parameters)
        for key in backend.param_names:
            if key not in owners:
                claim(key, "galactic")

    if phot:
        for name, prior in source.items():
            declare(f"Fs_{name}", prior)
        if joint:
            for name, prior in _per_dataset(phot.blend, names).items():
                declare(f"Fb_{name}", prior)
            for name, scale in _per_dataset(phot.log_scale, names).items():
                (declare if isinstance(scale, Prior) else fix)(f"log_k_{name}", scale)

    for key, prior in spec.priors.items():
        if isinstance(prior, Isotropic):
            if key != "piE" or not system.lens.parallax:
                errors.append("Isotropic is a piE prior for a parallax model")
            elif claim("piEN", "piE") and claim("piEE", "piE"):
                backend.uniform_parallax_amplitude(prior.amplitude.lower, prior.amplitude.upper)
        else:
            declare(key, prior)
    for key, value in spec.fixed.items():
        fix(key, value)

    quantities = {}
    for q in system.derived:
        if claim(q.name, "derived"):
            quantities[q.name] = q
    try:
        order = TopologicalSorter({k: q.inputs for k, q in quantities.items()}).static_order()
        backend._quantities = tuple(quantities[k] for k in order if k in quantities)
    except CycleError as error:
        raise ValueError(f"Cyclic definitions: {' -> '.join(error.args[1])}") from error
    for obs in (*spec.constraints, *spec.observations):
        if obs.name in inputs or obs.name in (
            "photometry",
            "galactic",
            "stellar",
            "light_curve_likelihood",
            "galactic_prior",
            "theta_star_relation",
        ):
            errors.append(f"Duplicate or reserved observation name {obs.name}")
        inputs[obs.name] = obs.inputs
        if isinstance(obs, Constraint):
            backend.guard(obs.test)
        else:
            data_ids[obs.name] = obs.data_ids
            backend.add_engine(obs, priority=120, label=obs.name)

    used = {}
    for consumer, ids in data_ids.items():
        for data_id in ids:
            if data_id in used:
                errors.append(f"Data {data_id} used by both {used[data_id]} and {consumer}")
            used[data_id] = consumer
    consumers = {}
    for consumer, keys in [*inputs.items(), *((q.name, q.inputs) for q in quantities.values())]:
        for key in keys:
            consumers.setdefault(key, []).append(consumer)
    missing = {k: tuple(v) for k, v in consumers.items() if k not in owners}
    if phot and not joint:
        for name in names:
            if name not in shared and f"Fs_{name}" in owners:
                errors.append(f"Fs_{name} is profiled. Declare its prior in Photometry(source=...)")
            if f"Fb_{name}" in owners:
                errors.append(f"Fb_{name} is profiled. Use Photometry(flux='joint', ...)")
    for key in sorted(owners.keys() - consumers.keys() - quantities.keys()):
        errors.append(f"Unused physical parameter {key}")
    if not backend.param_names:
        errors.append("No sampled parameters")
    if not errors and not missing:
        if phot:
            if joint:
                backend.likelihood("gaussian")
            else:
                backend.likelihood("profile", shared_source=shared)
        backend._validate_configuration()
    return _Plan(backend, inputs, owners, data_ids, shared, Check(missing, tuple(errors)))
