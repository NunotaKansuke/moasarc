"""Compilation of a physical :class:`moasarc.Model` into a JAX HMC target."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any

import numpy as np

from .parameterization import (
    ConditionalParallaxModel,
    ParameterizationConfig,
    _prior_initial,
    build_parameterization,
)
from .priors import Prior


def _call_named(fn, values):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**values)
    parameters = signature.parameters
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return fn(**values)
    if len(parameters) == 1 and next(iter(parameters)) in {"values", "params", "parameters"}:
        return fn(values)
    kwargs = {name: values[name] for name in parameters if name in values}
    missing = [
        name for name, item in parameters.items()
        if name not in kwargs
        and item.default is inspect.Parameter.empty
        and name != "context"
    ]
    if missing:
        raise TypeError(
            f"HMC term {getattr(fn, '__name__', type(fn).__name__)!r} requires "
            "unknown parameter(s): " + ", ".join(missing)
        )
    if "context" in parameters:
        raise TypeError(
            "mutable EvaluationContext terms are not HMC-compatible; expose a "
            "pure JAX term that returns its log density"
        )
    return fn(**kwargs)


def _term_callable(term):
    fn = getattr(term, "fn", None)
    if fn is not None:
        return lambda values: _call_named(fn, values)

    component = getattr(term, "component", None)
    if component is None:
        raise TypeError(f"unsupported HMC term {type(term).__name__}")
    for name in (
        "jax_evaluate",
        "jax_log_likelihood",
        "jax_log_density",
        "log_density_jax",
    ):
        method = getattr(component, name, None)
        if method is not None:
            return lambda values, method=method: method(values)
    if getattr(component, "hmc_compatible", False) or getattr(
        component, "jax_compatible", False
    ):
        method = next(
            (
                getattr(component, name, None)
                for name in ("evaluate", "log_likelihood", "log_density")
                if getattr(component, name, None) is not None
            ),
            None,
        )
        if method is not None:
            return lambda values, method=method: method(values)
        if callable(component):
            return lambda values: _call_named(component, values)
    raise TypeError(
        f"component {type(component).__name__!r} has no JAX log-density method"
    )


@dataclass(frozen=True)
class GradientCheck:
    log_density: float
    gradient: np.ndarray

    @property
    def finite(self):
        return bool(np.isfinite(self.log_density) and np.all(np.isfinite(self.gradient)))


class CompiledTarget:
    """Pure differentiable target consumed by NUTS and diagnostics."""

    def __init__(
        self,
        model,
        *,
        parameterization: ParameterizationConfig | str = "auto",
        conditional_parallax: ConditionalParallaxModel | None = None,
        initial_values=None,
        jit=True,
    ):
        import jax

        if isinstance(parameterization, str):
            parameterization = ParameterizationConfig(parallax=parameterization)
        if not isinstance(parameterization, ParameterizationConfig):
            raise TypeError("parameterization must be a ParameterizationConfig or chart name")
        if getattr(model, "_reparams", None):
            raise RuntimeError(
                "model.reparam() is not supported by the HMC target; declare "
                "physical parameters and select a built-in chart"
            )
        parameters = tuple(model._parameters)
        if not parameters:
            raise RuntimeError("HMC model has no sampled parameters")
        for parameter in parameters:
            method = getattr(type(parameter.prior), "jax_log_prob", None)
            if method is None or method is Prior.jax_log_prob:
                raise TypeError(
                    f"prior for {parameter.name!r} must implement jax_log_prob()"
                )

        event = getattr(model, "event", None)
        sky = getattr(event, "sky", None)
        effective_initial = {
            parameter.name: _prior_initial(parameter.prior)
            for parameter in parameters
        }
        initialization_values = {**model._fixed, **effective_initial}
        for term in sorted(model._terms, key=lambda item: item.priority):
            method = getattr(
                getattr(term, "component", None), "suggest_initial_values", None
            )
            if method is not None:
                suggested = method(initialization_values)
                effective_initial.update(suggested)
                initialization_values.update(suggested)
        if initial_values:
            effective_initial.update(initial_values)
        self.model = model
        self.parameterization = build_parameterization(
            parameters,
            config=parameterization,
            sky=sky,
            conditional_model=conditional_parallax,
            initial_values=effective_initial,
            source_flux_chart=getattr(model, "_source_flux_chart", None),
        )
        self._parameters = parameters
        self._fixed = dict(model._fixed)
        self._guards = tuple(model._guards)
        available = {parameter.name for parameter in parameters} | set(self._fixed)
        for term in model._terms:
            required = getattr(
                getattr(term, "component", None), "required_parameters", ()
            )
            missing = [name for name in required if name not in available]
            if missing:
                raise ValueError(
                    "the light-curve likelihood requires model parameters: "
                    + ", ".join(missing)
                    + ". Named joint likelihoods declare flux parameters "
                    "automatically; direct components require explicit priors."
                )
        self._terms = tuple(
            (int(term.priority), getattr(term, "label", type(term).__name__), _term_callable(term))
            for term in sorted(model._terms, key=lambda item: item.priority)
        )

        raw_log_density = self._build_log_density()
        self.log_density = jax.jit(raw_log_density) if jit else raw_log_density
        raw_decode = self._build_decode()
        self.decode = jax.jit(raw_decode) if jit else raw_decode
        self.value_and_grad = jax.jit(jax.value_and_grad(raw_log_density)) if jit else jax.value_and_grad(raw_log_density)
        self.potential_fn = lambda position: -self.log_density(position)

    @property
    def dimension(self):
        return self.parameterization.dimension

    @property
    def coordinate_names(self):
        return self.parameterization.coordinate_names

    @property
    def physical_names(self):
        return self.parameterization.physical_names

    @property
    def initial_position(self):
        return np.asarray(self.parameterization.initial_position, dtype=float)

    def _build_decode(self):
        fixed = self._fixed
        parameterization = self.parameterization

        def decode(position):
            sampled, _logdet = parameterization.decode(position)
            return {**fixed, **sampled}

        return decode

    def _build_log_density(self):
        import jax
        import jax.numpy as jnp

        parameters = self._parameters
        fixed = self._fixed
        guards = self._guards
        terms = self._terms
        parameterization = self.parameterization

        def evaluate_terms(values, base):
            total = base
            for _priority, _label, term in terms:
                total = total + jnp.asarray(term(values))
            return total

        def log_density(position):
            sampled, logdet = parameterization.decode(position)
            values = {**fixed, **sampled}
            total = logdet
            for parameter in parameters:
                total = total + parameter.prior.jax_log_prob(values[parameter.name])
            if guards:
                valid = jnp.asarray(True)
                for guard in guards:
                    valid = valid & jnp.asarray(_call_named(guard, values), dtype=bool)
                total = jax.lax.cond(
                    valid,
                    lambda operand: evaluate_terms(values, operand),
                    lambda operand: jnp.asarray(-jnp.inf, dtype=operand.dtype),
                    total,
                )
            else:
                total = evaluate_terms(values, total)
            return jnp.where(jnp.isfinite(total), total, -jnp.inf)

        return log_density

    def encode(self, values):
        return self.parameterization.encode(values)

    def decode_samples(self, positions):
        import jax
        import jax.numpy as jnp

        positions = jnp.asarray(positions)
        leading = positions.shape[:-1]
        flat = positions.reshape((-1, self.dimension))
        decoded = jax.vmap(self.decode)(flat)
        return {
            name: np.asarray(value).reshape(leading + np.asarray(value).shape[1:])
            for name, value in decoded.items()
        }

    def check_gradients(self, position=None):
        position = self.initial_position if position is None else np.asarray(position, dtype=float)
        value, gradient = self.value_and_grad(position)
        return GradientCheck(float(value), np.asarray(gradient, dtype=float))

    def metadata(self):
        return {
            "dimension": self.dimension,
            "parameterization": self.parameterization.metadata(),
            "terms": [label for _priority, label, _term in self._terms],
        }


__all__ = ["CompiledTarget", "GradientCheck"]
