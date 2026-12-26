"""Compilation of a :class:`moasarc.BayesModel` into a JAX HMC target."""

from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
from typing import Any

import numpy as np

from .parameterization import (
    ConditionalParallaxModel,
    ParameterizationConfig,
    _prior_initial,
    build_parameterization,
)
from .priors import LogFlat, Prior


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


def _with_derived(values, quantities):
    """Evaluate deterministic dependencies in the model's topological order."""
    for quantity in quantities:
        values[quantity.name] = quantity.evaluate(values)
    return values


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
        if isinstance(parameterization, str):
            parameterization = ParameterizationConfig(parallax=parameterization)
        if not isinstance(parameterization, ParameterizationConfig):
            raise TypeError("parameterization must be a ParameterizationConfig or chart name")
        if getattr(model, "_reparams", None):
            raise RuntimeError(
                "model.reparam() is not supported by the HMC target; declare "
                "physical parameters and select a built-in chart"
            )
        radial_bounds = model._parallax_amplitude_bounds
        if radial_bounds is not None and parameterization.parallax == "auto":
            parameterization = replace(parameterization, parallax="gaussian_radial" if radial_bounds[0] == 0 else "radial_square")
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
        if radial_bounds is not None and not ({"piEN", "piEE"} & set(initial_values or {})):
            # Start near a static solution without placing the vector in the excluded hole.
            lower, upper = radial_bounds
            if lower == 0 and parameterization.parallax != "gaussian_radial":
                effective_initial["piEN"] = 0.5 * upper
            else:
                effective_initial["piEN"] = np.sqrt(lower) * np.sqrt(upper)
        requested_initial = {}
        sampled_names = {parameter.name for parameter in parameters}
        if initial_values:
            available_initial = sampled_names
            unknown = sorted(set(initial_values) - available_initial)
            if unknown:
                raise ValueError(
                    "initial values refer to unknown model parameters: "
                    + ", ".join(unknown)
                )
            requested_initial = {name: float(value) for name, value in initial_values.items()}
            nonfinite = sorted(
                name for name, value in requested_initial.items() if not np.isfinite(value)
            )
            if nonfinite:
                raise ValueError(
                    "initial values must be finite: " + ", ".join(nonfinite)
                )
            effective_initial.update(requested_initial)
        # Orbit adapters produce the physical LOM values needed by the engine
        # from raw sampler coordinates.  Materialize a provisional plan before
        # asking initialization-aware components for source/blend fluxes so
        # their magnification calls see the same decoded geometry that the
        # eventual target will use.  This also lets the compile-boundary
        # preparation receive derived ``g1/g2/g3/lom_*`` values rather than a
        # stale or caller-duplicated copy.
        provisional_parameterization = None
        initialization_values = {**model._fixed, **effective_initial}
        if parameterization.orbit_adapter is not None:
            provisional_parameterization = build_parameterization(
                parameters,
                config=parameterization, radial_bounds=radial_bounds,
                sky=sky,
                conditional_model=conditional_parallax,
                initial_values=effective_initial,
                source_flux_chart=getattr(model, "_source_flux_chart", None),
            )
            provisional_decoded, _provisional_logdet = provisional_parameterization.decode(
                provisional_parameterization.initial_position,
                context=model._fixed,
            )
            initialization_values = {**model._fixed, **provisional_decoded}
        # Give initialization-aware components (notably the joint photometric
        # likelihood) the decoded physical initial values before they suggest
        # dependent values such as source/blend fluxes. Explicit values for a
        # dependent parameter still win over the suggestion below.
        self._component_terms = tuple(sorted(model._terms, key=lambda item: item.priority))
        self._quantities = tuple(getattr(model, "_quantities", ()))
        _with_derived(initialization_values, self._quantities)
        for term in self._component_terms:
            method = getattr(
                getattr(term, "component", None), "suggest_initial_values", None
            )
            if method is not None:
                suggested = method(initialization_values)
                for name, value in suggested.items():
                    if name in requested_initial:
                        continue
                    if name not in sampled_names:
                        raise ValueError(
                            f"initialization component suggested unknown sampled "
                            f"parameter {name!r}"
                        )
                    numeric = float(value)
                    if not np.isfinite(numeric):
                        raise ValueError(
                            f"suggested initial value for {name!r} must be finite"
                        )
                    effective_initial[name] = numeric
                    initialization_values[name] = numeric
                _with_derived(initialization_values, self._quantities)
        if provisional_parameterization is not None:
            # Source-flux and theta-star suggestions can themselves change the
            # context of an orbit adapter.  Decode once more after all such
            # suggestions so engine preparation and the final chart share the
            # same theta-star-dependent LOM values.
            provisional_parameterization = build_parameterization(
                parameters,
                config=parameterization, radial_bounds=radial_bounds,
                sky=sky,
                conditional_model=conditional_parallax,
                initial_values=effective_initial,
                source_flux_chart=getattr(model, "_source_flux_chart", None),
            )
            provisional_decoded, _provisional_logdet = provisional_parameterization.decode(
                provisional_parameterization.initial_position,
                context=model._fixed,
            )
            initialization_values = {**model._fixed, **provisional_decoded}
        source_radius_condition = None
        physics = model.microlensing
        if (physics is not None and not physics.parallax and physics.orbital_motion == "static"
                and physics.xallarap == "none" and physics.source == "single"
                and parameterization.orbit_adapter is None):
            source_radius_condition = getattr(
                model._galactic_prior_term, "source_radius_condition", None
            )
            if source_radius_condition is not None:
                name, moments = source_radius_condition
                if name not in requested_initial and any(
                    p.name == name and isinstance(p.prior, LogFlat) for p in parameters
                ):
                    center, _ = moments(initialization_values)
                    effective_initial[name] = float(np.exp(center))
                    initialization_values[name] = effective_initial[name]
        _with_derived(initialization_values, self._quantities)
        # Engine preparation is a compile-boundary operation.  It sees the
        # same concrete physical initial values that initialize the chart and
        # therefore cannot be repeated independently by prediction and
        # likelihood evaluation.  Non-prepared curves return a no-op report.
        if getattr(model, "_microlensing_curves", None) is not None:
            model.prepare(initialization_values)
        self._initial_values = dict(effective_initial)
        self.model = model
        self.parameterization = build_parameterization(
            parameters,
            config=parameterization, radial_bounds=radial_bounds,
            sky=sky,
            conditional_model=conditional_parallax,
            initial_values=effective_initial,
            source_flux_chart=getattr(model, "_source_flux_chart", None),
            distance_support=getattr(model._galactic_prior_term, "distance_support", None),
            requested_initial=requested_initial,
            source_radius_condition=source_radius_condition,
            fixed_values=model._fixed,
        )
        orbit_adapter = self.parameterization.orbit_adapter
        if orbit_adapter is not None:
            fixed_derived = sorted(
                set(self.parameterization.derived_names) & set(model._fixed)
            )
            if fixed_derived:
                raise ValueError(
                    "orbit adapter outputs cannot also be fixed model values: "
                    + ", ".join(fixed_derived)
                )
            model_epoch = getattr(getattr(model, "microlensing", None), "t_ref", None)
            adapter_epoch = getattr(orbit_adapter, "lom_reference_epoch", None)
            if model_epoch is not None and adapter_epoch is not None:
                if not np.isclose(float(model_epoch), float(adapter_epoch), rtol=0.0, atol=1e-10):
                    raise ValueError(
                        "orbit adapter LOM reference epoch does not match "
                        f"MicrolensModel.t_ref: {adapter_epoch!r} != {model_epoch!r}"
                    )
        # Materialize once so invalid initial values fail at compile time rather
        # than only when NUTS first asks for its initial position.
        self._initial_position = np.asarray(
            self.parameterization.initial_position, dtype=float
        )
        self._parameters = parameters
        self._fixed = dict(model._fixed)
        self._has_galactic_prior = model._galactic_prior_term is not None
        self._guards = tuple(model._guards)
        available = (
            {parameter.name for parameter in parameters}
            | set(self._fixed)
            | set(self.derived_names)
        )
        if orbit_adapter is not None:
            adapter_config = getattr(orbit_adapter, "config", None)
            theta_order = tuple(getattr(adapter_config, "theta_coordinate_order", ()))
            theta_physical = {"t0", "tE", "u0", "rho", "q", "s", "alpha"}
            has_theta = (
                set(theta_order).issubset(available)
                or theta_physical.issubset(available)
            )
            context_names = {
                getattr(adapter_config, "theta_star_name", "theta_star"),
                getattr(adapter_config, "pi_en_name", "piEN"),
                getattr(adapter_config, "pi_ee_name", "piEE"),
            }
            missing_context = sorted(name for name in context_names if name not in available)
            if not has_theta:
                missing_context.extend(sorted(theta_physical - available))
            if missing_context:
                raise ValueError(
                    "orbit adapter context is missing model values: "
                    + ", ".join(dict.fromkeys(missing_context))
                )
        for term in model._terms:
            required = getattr(
                getattr(term, "component", None), "required_parameters", ()
            )
            missing = [name for name in required if name not in available]
            if missing:
                if getattr(term, "label", None) == "galactic_prior":
                    raise ValueError(
                        "galactic_prior requires model parameters: "
                        + ", ".join(missing)
                        + ". Declare them with model.prior() or model.fixed()."
                    )
                raise ValueError(
                    "the light-curve likelihood requires model parameters: "
                    + ", ".join(missing)
                    + ". Named joint likelihoods declare flux parameters "
                    "automatically; direct components require explicit priors."
                )
        self._terms = tuple(
            (int(term.priority), getattr(term, "label", type(term).__name__), _term_callable(term))
            for term in self._component_terms
            # In the Gaussian chart this joint prior and its Jacobian form
            # one standard-normal base density, also for split potentials.
            if not (self.parameterization.config.parallax == "gaussian_radial"
                    and term.label == "uniform_parallax_amplitude")
        )

        self._jit = bool(jit)
        self._configure_jax()

    def _configure_jax(self):
        import jax

        raw_log_density = self._build_log_density()
        self.log_density = jax.jit(raw_log_density) if self._jit else raw_log_density
        raw_decode = self._build_decode()
        self.decode = jax.jit(raw_decode) if self._jit else raw_decode
        self.value_and_grad = jax.jit(jax.value_and_grad(raw_log_density)) if self._jit else jax.value_and_grad(raw_log_density)
        # NumPyro's pure-callback executes on a host callback thread.  A JAX
        # jitted function can otherwise be compiled a second time there even
        # when the same executable was already compiled by the main thread.
        # NUTS calls ``prepare_callback_evaluator`` after its finite check so
        # the callback receives one thread-independent executable.
        self._callback_value_and_grad = None
        self.potential_fn = lambda position: -self.log_density(position)
        # NumPyro differentiates ``potential_fn`` while compiling its HMC
        # kernel. For large photometric targets that can inline the complete
        # likelihood into the dynamic NUTS tree and create a very large CPU
        # executable. Keep a second, explicitly host-boundary path that
        # reuses the already compiled value-and-gradient executable below.
        self.callback_potential_fn = self._build_callback_potential()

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
    def derived_names(self):
        return self.parameterization.derived_names + tuple(q.name for q in self._quantities)

    @property
    def output_names(self):
        return self.parameterization.output_names + tuple(q.name for q in self._quantities)

    @property
    def initial_position(self):
        return self._initial_position.copy()

    def _build_decode(self):
        fixed = self._fixed
        parameterization = self.parameterization
        quantities = self._quantities

        def decode(position):
            sampled, _logdet = parameterization.decode(position, context=fixed)
            return _with_derived({**fixed, **sampled}, quantities)

        return decode

    def build_fast_potential(self, slow_labels=("light_curve_likelihood",)):
        """Pure-JAX potential of every term except the ``slow_labels`` terms.

        Together with the slow terms this is the exact target, so a
        multiple-time-step integrator that evaluates the two force groups at
        different rates still samples the true posterior; it only changes
        how the trajectory is discretized.
        """

        import jax

        return self.build_group_potential(
            lambda label: label not in frozenset(slow_labels)
        )

    def build_group_potential(self, keep):
        """Pure-JAX potential of the priors/chart plus the terms with ``keep(label)``."""

        import jax

        group = jax.jit(self._build_log_density(keep=keep))
        return lambda position: -group(position)

    @property
    def term_labels(self):
        return tuple(label for _priority, label, _term in self._terms)

    def _build_log_density(self, keep=None, *, replacements=None):
        import jax
        import jax.numpy as jnp

        gaussian_radial = self.parameterization.config.parallax == "gaussian_radial"
        parameters = self._parameters
        fixed = self._fixed
        guards = self._guards
        terms = tuple(
            (priority, label, (replacements or {}).get(label, term))
            for priority, label, term in self._terms
            if keep is None or keep(label)
        )
        parameterization = self.parameterization
        quantities = self._quantities

        def evaluate_terms(values, base):
            total = base
            for _priority, _label, term in terms:
                total = total + jnp.asarray(term(values))
            return total

        def log_density(position):
            sampled, logdet = parameterization.decode(
                position, context=fixed, include_gaussian_radial_prior=gaussian_radial
            )
            values = _with_derived({**fixed, **sampled}, quantities)
            total = logdet
            for parameter in parameters:
                total = total + parameter.prior.jax_log_prob(values[parameter.name])
            # A sampler chart can reject a point by returning ``-inf`` in its
            # Jacobian/support term.  This is especially important for the
            # Kepler adapter: an invalid raw orbital proposal must not still
            # run the expensive photometric, finite-source, and Galactic terms
            # before the final ``isfinite`` cleanup turns the result into
            # ``-inf``.  Keep the support gate unconditional; explicit model
            # guards add further restrictions to the same gate.
            valid = jnp.isfinite(total)
            for guard in guards:
                valid = valid & jnp.asarray(_call_named(guard, values), dtype=bool)
            total = jax.lax.cond(
                valid,
                lambda operand: evaluate_terms(values, operand),
                lambda operand: jnp.asarray(-jnp.inf, dtype=operand.dtype),
                total,
            )
            return jnp.where(jnp.isfinite(total), total, -jnp.inf)

        return log_density

    def _build_callback_potential(self, value_and_grad=None):
        """Build a reverse-mode potential with a fixed JAX callback boundary.

        ``self.value_and_grad`` is already a compiled target. Calling it
        through :func:`jax.pure_callback` prevents NumPyro's NUTS compilation
        from re-expanding the full photometric graph. The custom VJP supplies
        the exact gradient returned by that target; this is not a finite
        difference or an approximate-gradient path.

        The callback path intentionally supports reverse-mode differentiation,
        which is the mode used by NumPyro's default NUTS kernel. Forward-mode
        differentiation is not defined for this host-boundary function.
        """

        import jax
        import jax.numpy as jnp

        target = self
        dtype = np.asarray(self.initial_position).dtype
        result_shape_dtypes = (
            jax.ShapeDtypeStruct((), dtype),
            jax.ShapeDtypeStruct((self.dimension,), dtype),
        )

        def evaluate(position):
            evaluator = value_and_grad if value_and_grad is not None else target._callback_value_and_grad
            if evaluator is None:
                evaluator = target.value_and_grad
            value, gradient = evaluator(
                np.asarray(position, dtype=dtype)
            )
            return (
                np.asarray(-value, dtype=dtype),
                np.asarray(-gradient, dtype=dtype),
            )

        def value_and_grad_callback(position):
            # Keep the memory contract explicit when vectorized or parallel
            # chains are requested. The default moasarc chain method is
            # sequential, so this is normally one callback per evaluation.
            return jax.pure_callback(
                evaluate,
                result_shape_dtypes,
                jnp.asarray(position, dtype=dtype),
                vmap_method="sequential",
            )

        @jax.custom_vjp
        def potential(position):
            value, _gradient = value_and_grad_callback(position)
            return value

        def potential_fwd(position):
            value, gradient = value_and_grad_callback(position)
            return value, gradient

        def potential_bwd(gradient, cotangent):
            return (cotangent * gradient,)

        potential.defvjp(potential_fwd, potential_bwd)
        return potential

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
            if name in self.output_names
        }

    def check_gradients(self, position=None):
        position = self.initial_position if position is None else np.asarray(position, dtype=float)
        value, gradient = self.value_and_grad(position)
        return GradientCheck(float(value), np.asarray(gradient, dtype=float))

    def prepare_callback_evaluator(self, position=None):
        """Freeze the compiled value/gradient executable used by NUTS callbacks.

        The regular jitted callable is cached per JAX tracing context.  Calling
        it for the first time from ``jax.pure_callback`` can therefore repeat
        an expensive compilation that already happened during the initial
        gradient check.  ``Lowered.compile()`` returns a reusable executable
        object whose cache is independent of that callback thread.
        """

        if self._callback_value_and_grad is not None:
            return self._callback_value_and_grad
        if position is None:
            position = self.initial_position
        position = np.asarray(position, dtype=float)
        lower = getattr(self.value_and_grad, "lower", None)
        if not callable(lower):
            self._callback_value_and_grad = self.value_and_grad
        else:
            self._callback_value_and_grad = lower(position).compile()
        return self._callback_value_and_grad

    def parameterization_metadata(self):
        result = self.parameterization.metadata()
        if self._quantities:
            result.update(derived_names=list(self.derived_names), output_names=list(self.output_names))
        curves = getattr(self.model, "_microlensing_curves", None)
        if curves:
            geometry = getattr(curves[0].curve, "geometry", None)
            if geometry is not None and geometry.model.parallax:
                frame = geometry.frame_metadata()
                velocity = getattr(self.model._galactic_prior_term, "reference_velocity", None)
                if velocity is not None:
                    frame["galactic_reference_velocity_auyr"] = list(map(float, velocity))
                result["parallax_frame"] = frame
        return result

    def metadata(self):
        result = {
            "dimension": self.dimension,
            "parameterization": self.parameterization_metadata(),
            "terms": [label for _priority, label, _term in self._terms],
            "galactic_prior": self._has_galactic_prior,
            "initial_values": dict(self._initial_values),
        }
        if self.model._parallax_amplitude_bounds is not None:
            result["uniform_parallax_amplitude"] = list(self.model._parallax_amplitude_bounds)
        curves = getattr(self.model, "_microlensing_curves", None)
        if curves is not None:
            plans = {}
            for term in curves:
                plan = getattr(term.curve, "_plan", None)
                if plan is not None:
                    plans[term.data.name] = plan.identity() | {"plan_hash": plan.plan_hash()}
            if plans:
                result["m1_evaluation_plans"] = plans
        reports = getattr(self.model, "_preparation_reports", None)
        if reports:
            result["engine_preparation"] = {
                name: report.as_dict()
                for name, report in reports.items()
                if hasattr(report, "as_dict")
            }
        return result


__all__ = ["CompiledTarget", "GradientCheck"]
