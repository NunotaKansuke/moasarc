"""Composable, backend-neutral posterior model.

The classes in this module deliberately use Python protocols instead of
importing numerical backends.  A magnification engine, a Galactic provider,
and a sampler can therefore evolve independently while sharing the same
posterior definition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from statistics import NormalDist
from typing import Any, Callable, Mapping

from .transforms import resolve_transform


@dataclass
class EvaluationContext:
    """Per-position auxiliary results shared by posterior components."""

    values: dict[str, Any]
    artifacts: dict[str, Any] = field(default_factory=dict)

    @property
    def fluxes(self):
        return self.artifacts.get("fluxes", {})

    @property
    def conditionals(self):
        return self.artifacts.get("conditionals", {})

    @property
    def flux_mode(self):
        return self.artifacts.get("flux_mode")


@dataclass
class _Parameter:
    name: str
    prior: Any
    transform: Any


class _CallableTerm:
    def __init__(self, fn, *, priority, label, kind=None):
        if not callable(fn):
            raise TypeError(f"{label} must be callable")
        self.fn = fn
        self.priority = int(priority)
        self.label = label
        self.kind = kind

    def evaluate(self, values, context):
        return float(_invoke(self.fn, values, context))


class _ObjectTerm:
    def __init__(self, component, *, priority, label=None, kind=None):
        self.component = component
        self.priority = int(priority)
        self.label = label or type(component).__name__
        self.kind = kind

    def evaluate(self, values, context):
        target = _first_method(
            self.component, "evaluate", "log_likelihood", "log_density"
        )
        if target is None:
            if not callable(self.component):
                raise TypeError(
                    f"component {self.label!r} must be callable or expose "
                    "evaluate()/log_likelihood()/log_density()"
                )
            target = self.component
        return float(_invoke_component(target, values, context))

    def evaluate_batch(self, values, contexts):
        target = _first_method(
            self.component,
            "evaluate_batch",
            "log_likelihood_batch",
            "log_density_batch",
        )
        if target is None:
            return [self.evaluate(row, ctx) for row, ctx in zip(values, contexts)]
        try:
            signature = inspect.signature(target)
            accepts_contexts = "contexts" in signature.parameters
        except (TypeError, ValueError):
            accepts_contexts = False
        if accepts_contexts:
            result = target(values, contexts=contexts)
        else:
            result = target(values)
        return [float(value) for value in result]


class _ThetaStarBase:
    """Shared flux-conditional machinery behind both theta-star modes.

    Both modes draw the per-dataset source fluxes from the fused likelihood's
    linear-flux conditional (Student-t ``mean``/``scale``/``df``) at the same
    deterministic Sobol points and push them through the user's JAX relation
    ``fn(flux_pytree) -> (log_theta_star_center, log_sigma)``.  They differ
    only in what is done with the resulting per-draw lognormal moments.
    """

    priority = 150
    label = "theta_star"
    kind = None

    def __init__(self, fn, *, samples, seed, jit):
        if not callable(fn):
            raise TypeError("theta_star expects a callable")
        if isinstance(samples, bool) or int(samples) != samples or samples < 1:
            raise ValueError("theta_star samples must be a positive integer")
        self.fn = fn
        self.samples = int(samples)
        self.seed = int(seed)
        self.jit = bool(jit)
        self._compiled = None
        self._points = {}

    def _qmc(self, dimensions):
        if dimensions not in self._points:
            try:
                from scipy.stats import qmc

                engine = qmc.Sobol(d=dimensions, scramble=True, seed=self.seed)
                if self.samples & (self.samples - 1) == 0:
                    points = engine.random_base2(int(math.log2(self.samples)))
                else:
                    points = engine.random(self.samples)
            except ImportError:
                # Deterministic stratification remains available for fixed-flux
                # use without making scipy a base dependency.
                import numpy as np

                base = (np.arange(self.samples, dtype=float) + 0.5) / self.samples
                points = np.column_stack(
                    [np.mod(base + (self.seed + axis) * 0.6180339887498949, 1.0)
                     for axis in range(dimensions)]
                )
            import numpy as np

            epsilon = np.finfo(float).eps
            self._points[dimensions] = np.clip(points, epsilon, 1.0 - epsilon)
        return self._points[dimensions]

    def _compile(self):
        if self._compiled is None:
            import jax

            fn = jax.vmap(jax.vmap(self.fn))
            self._compiled = jax.jit(fn) if self.jit else fn
        return self._compiled

    def _batch_layout(self, contexts):
        dataset_names = tuple(contexts[0].fluxes)
        if any(tuple(ctx.fluxes) != dataset_names for ctx in contexts):
            raise ValueError("theta_star batch requires consistent dataset names")
        conditional_names = tuple(contexts[0].conditionals)
        if any(tuple(ctx.conditionals) != conditional_names for ctx in contexts):
            raise ValueError("theta_star batch requires consistent flux conditionals")
        return dataset_names, conditional_names

    def _flux_draws(self, contexts, dataset_names, conditional_names, points):
        """Per-row flux pytree of shape ``(len(contexts), self.samples)``.

        Datasets with a linear-flux conditional receive deterministic
        Student-t draws at the Sobol ``points``; the remaining datasets keep
        their fitted (or sampled) point fluxes broadcast across draws.
        """
        import numpy as np
        from scipy.special import stdtrit

        nrows = len(contexts)
        flux_tree = {}
        for name in dataset_names:
            source = np.asarray(
                [ctx.fluxes[name]["Fs"] for ctx in contexts], dtype=float
            )[:, None]
            blend = np.asarray(
                [ctx.fluxes[name]["Fb"] for ctx in contexts], dtype=float
            )[:, None]
            if name in conditional_names:
                index = conditional_names.index(name)
                mean = np.asarray(
                    [ctx.conditionals[name]["mean"] for ctx in contexts]
                )[:, None]
                scale = np.asarray(
                    [ctx.conditionals[name]["scale"] for ctx in contexts]
                )[:, None]
                df = np.asarray(
                    [ctx.conditionals[name]["df"] for ctx in contexts]
                )[:, None]
                source = mean + scale * stdtrit(df, points[None, :, index])
            else:
                source = np.broadcast_to(source, (nrows, self.samples))
            flux_tree[name] = {
                "Fs": source,
                "Fb": np.broadcast_to(blend, (nrows, self.samples)),
            }
        return flux_tree

    def _relation_moments(self, flux_tree, nrows):
        """Push flux draws through ``fn``; return ``(centers, sigmas, magnitudes)``.

        ``magnitudes`` is ``None`` unless the relation additionally returns a
        band mapping of calibrated apparent magnitudes -- the source-photometry
        mode used by :meth:`Model.source_physical_prior`.  Every band array has
        the same walker x Sobol-node shape as ``centers``, so the colours
        handed to the Galactic prior cannot drift from the theta-star draw they
        were computed with.

        A magnitude-calibrated relation is undefined for non-positive source
        flux, so it is evaluated on a positive placeholder there; those nodes
        are masked out by the caller instead of poisoning the whole row.
        """
        import numpy as np

        safe_flux_tree = {
            name: {
                "Fs": np.where(entry["Fs"] > 0.0, entry["Fs"], 1.0),
                "Fb": entry["Fb"],
            }
            for name, entry in flux_tree.items()
        }
        try:
            result = self._compile()(safe_flux_tree)
            if not isinstance(result, tuple) or len(result) not in {2, 3}:
                raise ValueError(
                    "theta_star must return (log_center, log_sigma) or "
                    "(log_center, log_sigma, magnitudes)"
                )
            centers, sigmas = result[:2]
            magnitudes = result[2] if len(result) == 3 else None
            centers = np.asarray(centers, dtype=float)
            sigmas = np.asarray(sigmas, dtype=float)
        except Exception as exc:
            if self.jit:
                raise TypeError(
                    "theta_star callable must use jax.numpy operations; "
                    "pass jit=False only for debugging"
                ) from exc
            raise
        if centers.shape != (nrows, self.samples) or sigmas.shape != centers.shape:
            raise ValueError("theta_star must return scalar (log_center, log_sigma)")
        if magnitudes is not None:
            if not isinstance(magnitudes, Mapping) or not magnitudes:
                raise ValueError(
                    "theta_star magnitudes must be a non-empty band mapping"
                )
            magnitudes = {
                str(name): np.asarray(value, dtype=float)
                for name, value in magnitudes.items()
            }
            wrong = sorted(
                name for name, value in magnitudes.items()
                if value.shape != centers.shape
            )
            if wrong:
                raise ValueError(
                    "theta_star magnitudes must be walker x QMC arrays: "
                    + ", ".join(wrong)
                )
        return centers, sigmas, magnitudes

    def evaluate(self, values, context):
        return self.evaluate_batch([values], [context])[0]

    def pushforward(self, context):
        """Flux conditionals and the implied log-theta-star pushforward.

        This is the public hook for proposal construction (LAPS H2-2,
        ``FluxConditionalBlock``): given an :class:`EvaluationContext` whose
        likelihood artifacts are already populated, return the per-dataset
        flux conditionals together with the deterministic Sobol draws of the
        source fluxes and of ``log(theta*)`` that the theta-star machinery
        uses at this position.  Identical for both modes; prefer
        :meth:`Model.theta_star_pushforward` from user code.
        """
        import numpy as np
        from scipy.special import ndtri

        dataset_names, conditional_names = self._batch_layout([context])
        points = self._qmc(len(conditional_names) + 1)
        flux_tree = self._flux_draws(
            [context], dataset_names, conditional_names, points
        )
        centers, sigmas, _ = self._relation_moments(flux_tree, 1)
        scatter = ndtri(points[:, -1])
        return {
            "fluxes": {name: dict(context.fluxes[name]) for name in dataset_names},
            "conditionals": {
                name: dict(context.conditionals[name])
                for name in conditional_names
            },
            "flux_draws": {
                name: np.asarray(flux_tree[name]["Fs"][0])
                for name in dataset_names
            },
            "log_centers": centers[0],
            "log_sigmas": sigmas[0],
            "log_theta_star": centers[0] + sigmas[0] * scatter,
        }


class _ThetaStarTerm(_ThetaStarBase):
    """JIT-vectorized theta-star/flux conditional quadrature (default mode)."""

    mode = "quadrature"

    def evaluate_batch(self, values, contexts):
        import numpy as np
        from scipy.special import ndtri

        del values
        if not contexts:
            return []
        dataset_names, conditional_names = self._batch_layout(contexts)
        points = self._qmc(len(conditional_names) + 1)
        nrows = len(contexts)
        flux_tree = self._flux_draws(contexts, dataset_names, conditional_names, points)
        centers, sigmas, magnitude_tree = self._relation_moments(flux_tree, nrows)
        # Validity is judged per (row, node): the target at one point cannot
        # depend on which other points share its evaluation batch, and a
        # sparsely observed colour band must not invalidate every otherwise
        # good flux-QMC node of the same walker.  A row whose nodes are all
        # invalid still collapses to -inf, exactly as before.
        node_valid = np.ones((nrows, self.samples), dtype=bool)
        for name in dataset_names:
            source = np.asarray(flux_tree[name]["Fs"], dtype=float)
            node_valid &= np.isfinite(source) & (source > 0.0)
        node_valid &= np.isfinite(centers) & np.isfinite(sigmas) & (sigmas >= 0.0)
        centers = np.where(np.isfinite(centers), centers, 0.0)
        sigmas = np.where(np.isfinite(sigmas) & (sigmas >= 0.0), sigmas, 0.0)
        if magnitude_tree is not None:
            for name, value in magnitude_tree.items():
                node_valid &= np.isfinite(value)
                magnitude_tree[name] = np.where(np.isfinite(value), value, 0.0)
        normal = ndtri(points[:, -1])[None, :]
        with np.errstate(invalid="ignore"):
            theta_stars = np.exp(centers + sigmas * normal)
        results = []
        for index, context in enumerate(contexts):
            if not np.any(node_valid[index]):
                results.append(float("-inf"))
                continue
            context.artifacts["theta_star_samples"] = theta_stars[index]
            context.artifacts["source_node_valid"] = node_valid[index]
            context.artifacts["theta_star_fluxes"] = {
                name: {
                    "Fs": np.asarray(flux_tree[name]["Fs"])[index],
                    "Fb": np.asarray(flux_tree[name]["Fb"])[index],
                }
                for name in dataset_names
            }
            if magnitude_tree is not None:
                context.artifacts["source_magnitude_samples"] = {
                    name: value[index] for name, value in magnitude_tree.items()
                }
            results.append(0.0)
        return results


class _ThetaStarExplicitTerm(_ThetaStarBase):
    """Relation density of an explicitly sampled ``log(theta*)`` coordinate.

    With ``x = log(theta*)`` read from the model parameters, this term
    contributes ``log E_{Fs ~ p(Fs|y,d)}[ Normal(x; c(Fs), sigma(Fs)) ]`` —
    the flux-conditional average of the relation's lognormal expressed as a
    density in ``x``.  Together with the Galactic term's pointwise
    ``log_density(theta, context={'thS': exp(x)})`` this makes the joint
    target's marginal over ``x`` exactly equal to the quadrature-mode target
    (same integral, restructured), with no per-evaluation theta-star
    marginalization and no artifacts plumbing.

    The relation scatter must be strictly positive in this mode: a
    zero-width lognormal is a delta function in the sampled coordinate, so
    rows with ``sigma <= 0`` evaluate to ``-inf``.
    """

    mode = "explicit"
    kind = "prior"

    def __init__(self, fn, *, samples, seed, jit, param):
        super().__init__(fn, samples=samples, seed=seed, jit=jit)
        self.param = str(param)

    def _coordinates(self, values):
        try:
            return [float(row[self.param]) for row in values]
        except KeyError as exc:
            raise RuntimeError(
                f"explicit theta_star mode samples {self.param!r}; register it "
                f"with model.param({self.param!r}, moasarc.Flat(lower, upper)) "
                "or fix it with model.fixed()"
            ) from exc

    def evaluate_batch(self, values, contexts):
        import numpy as np

        if not contexts:
            return []
        dataset_names, conditional_names = self._batch_layout(contexts)
        points = self._qmc(len(conditional_names) + 1)
        nrows = len(contexts)
        flux_tree = self._flux_draws(contexts, dataset_names, conditional_names, points)
        coordinates = np.asarray(self._coordinates(values), dtype=float)
        centers, sigmas, magnitudes = self._relation_moments(flux_tree, nrows)
        if magnitudes is not None:
            raise ValueError(
                "explicit theta_star mode cannot consume a magnitude-returning "
                "relation; use mode='quadrature' (Model.source_physical_prior)"
            )
        valid = (
            np.all(np.isfinite(centers), axis=1)
            & np.all(np.isfinite(sigmas), axis=1)
            & np.all(sigmas > 0.0, axis=1)
            & np.isfinite(coordinates)
        )
        result = np.full(nrows, float("-inf"))
        if np.any(valid):
            center = centers[valid]
            sigma = sigmas[valid]
            z = (coordinates[valid, None] - center) / sigma
            log_pdf = -0.5 * z * z - np.log(sigma) - 0.5 * math.log(2.0 * math.pi)
            peak = np.max(log_pdf, axis=1)
            with np.errstate(invalid="ignore"):
                averaged = peak + np.log(
                    np.mean(np.exp(log_pdf - peak[:, None]), axis=1)
                )
            result[valid] = np.where(np.isfinite(peak), averaged, float("-inf"))
        return result.tolist()


class _GalacticTerm:
    """Duck-typed adapter for gapmoe and compatible physical providers."""

    def __init__(
        self,
        provider,
        *,
        names=None,
        context=None,
        magnitudes=None,
        joint=False,
        priority=None,
    ):
        self.provider = provider
        self.names = tuple(names if names is not None else getattr(provider, "names", ()))
        if not self.names:
            raise TypeError("Galactic provider must expose names or receive names=...")
        if not hasattr(provider, "log_density"):
            raise TypeError("Galactic provider must expose log_density()")
        self.context_factory = context
        self.magnitudes_factory = magnitudes
        self.joint = bool(joint)
        if self.joint and not hasattr(provider, "log_joint_density"):
            raise TypeError("joint Galactic provider must expose log_joint_density()")
        self.priority = int(
            200
            if priority is None and (callable(context) or callable(magnitudes))
            else 20 if priority is None else priority
        )
        self.label = "galactic_prior"
        self.kind = "prior"
        self.theta_star_param = None
        self._joint_compiled = None
        self._physical_compiled = None

    def _theta_star_value(self, values):
        """``exp`` of the explicit ``log(theta*)`` coordinate, ``inf`` on overflow."""
        try:
            log_theta_star = float(values[self.theta_star_param])
        except KeyError as exc:
            raise RuntimeError(
                f"explicit theta_star mode samples {self.theta_star_param!r}; "
                f"register it with model.param({self.theta_star_param!r}, "
                "moasarc.Flat(lower, upper)) or fix it with model.fixed()"
            ) from exc
        try:
            return math.exp(log_theta_star)
        except OverflowError:
            return float("inf")

    def _arguments(self, values, evaluation_context):
        missing = [name for name in self.names if name not in values]
        if missing:
            raise KeyError("Galactic parameters are unavailable: " + ", ".join(missing))
        theta = [values[name] for name in self.names]
        context = _resolve_factory(self.context_factory, values, evaluation_context)
        magnitudes = _resolve_factory(
            self.magnitudes_factory, values, evaluation_context
        )
        if self.theta_star_param is not None:
            context = {} if context is None else dict(context)
            context["thS"] = self._theta_star_value(values)
        return theta, context, magnitudes

    def evaluate(self, values, evaluation_context):
        if "theta_star_samples" in evaluation_context.artifacts:
            return self.evaluate_batch([values], [evaluation_context])[0]
        theta, context, magnitudes = self._arguments(values, evaluation_context)
        if self.theta_star_param is not None and not math.isfinite(context["thS"]):
            return float("-inf")
        valid = getattr(self.provider, "is_valid", None)
        if valid is not None and not bool(valid(theta, context=context)):
            return float("-inf")
        kwargs = {"context": context}
        if magnitudes is not None:
            kwargs["magnitudes"] = magnitudes
        target = (
            self.provider.log_joint_density if self.joint
            else self.provider.log_density
        )
        return float(target(theta, **kwargs))

    def evaluate_batch(self, values, contexts):
        if contexts and all("theta_star_samples" in ctx.artifacts for ctx in contexts):
            return self._evaluate_theta_star_batch(values, contexts)
        if self.theta_star_param is not None:
            return self._evaluate_explicit_theta_star_batch(values, contexts)
        # gapmoe can batch the expensive hidden-variable integral when all rows
        # share fixed context/magnitudes.  Row-dependent factories retain exact
        # scalar semantics.
        batch = getattr(self.provider, "log_density_batch", None)
        if batch is None or callable(self.context_factory) or callable(self.magnitudes_factory):
            return [self.evaluate(row, ctx) for row, ctx in zip(values, contexts)]
        arguments = [self._arguments(row, ctx) for row, ctx in zip(values, contexts)]
        theta = [item[0] for item in arguments]
        context = arguments[0][1] if arguments else None
        magnitudes = arguments[0][2] if arguments else None
        valid = getattr(self.provider, "is_valid", None)
        valid_rows = [True] * len(values)
        if valid is not None:
            valid_rows = [bool(valid(item[0], context=item[1])) for item in arguments]
        if not any(valid_rows):
            return [float("-inf")] * len(values)
        valid_theta = [item for item, keep in zip(theta, valid_rows) if keep]
        kwargs = {"context": context}
        if magnitudes is not None:
            kwargs["magnitudes"] = magnitudes
        if self.joint:
            kwargs["joint"] = True
        result = iter(float(value) for value in batch(valid_theta, **kwargs))
        return [next(result) if keep else float("-inf") for keep in valid_rows]

    def _ensure_joint_compiled(self):
        """JIT ``vmap`` of the provider's density over theta-star draws.

        Signature ``(row, theta_stars, source_magnitudes, node_valid)``.
        ``source_magnitudes`` is either ``None`` -- the fixed-magnitude (or
        magnitude-free) case, where any ``galactic_prior(magnitudes=...)``
        mapping is used unchanged -- or a band mapping of per-node magnitudes
        produced by a source-photometry relation, in which case each
        theta-star draw is paired with the colours computed from the very same
        flux draw.  ``node_valid`` masks nodes whose flux draw made the
        relation undefined.

        For a row with a single draw the log-mean-exp over draws reduces
        exactly to that draw's density, so the same compiled function serves
        both the quadrature marginalization and the explicit pointwise
        evaluation.
        """
        if self._joint_compiled is None:
            import jax
            import jax.numpy as jnp

            base_context = (
                {} if self.context_factory is None else dict(self.context_factory)
            )
            magnitudes = self.magnitudes_factory
            valid = getattr(self.provider, "is_valid", None)

            def evaluate_one(row, theta_stars, source_magnitudes, node_valid):
                def candidate(theta_s, current_magnitudes):
                    current = dict(base_context)
                    current["thS"] = theta_s
                    kwargs = {"context": current}
                    if source_magnitudes is not None:
                        kwargs["magnitudes"] = current_magnitudes
                    elif magnitudes is not None:
                        kwargs["magnitudes"] = magnitudes
                    target = (
                        self.provider.log_joint_density if self.joint
                        else self.provider.log_density
                    )
                    result = target(row, **kwargs)
                    if valid is not None:
                        result = jnp.where(
                            valid(row, context=current), result, -jnp.inf
                        )
                    return result

                if source_magnitudes is None:
                    weights = jax.vmap(
                        lambda theta_s: candidate(theta_s, None)
                    )(theta_stars)
                else:
                    weights = jax.vmap(candidate)(theta_stars, source_magnitudes)
                weights = jnp.where(node_valid, weights, -jnp.inf)
                finite = jnp.isfinite(weights)
                peak = jnp.max(jnp.where(finite, weights, -jnp.inf))
                mean = jnp.mean(jnp.where(finite, jnp.exp(weights - peak), 0.0))
                return peak + jnp.log(mean), weights

            self._joint_compiled = jax.jit(jax.vmap(evaluate_one))
        return self._joint_compiled

    @staticmethod
    def _pad_axis0(array, size):
        """Repeat ``array[:1]`` to lengthen its leading axis to ``size``."""
        import jax.numpy as jnp

        pad = int(size) - int(array.shape[0])
        if pad <= 0:
            return array
        tail = jnp.broadcast_to(array[:1], (pad,) + tuple(array.shape[1:]))
        return jnp.concatenate([array, tail], axis=0)

    def _run_joint_padded(self, theta, theta_star, magnitude_samples, node_valid):
        """Evaluate the compiled joint over a power-of-two batch bucket.

        ``_ensure_joint_compiled`` returns a ``jax.jit``\\ ted function that
        specialises on the leading batch dimension.  The parallel driver hands
        each worker a differently sized chunk on nearly every SMC step, so a
        raw call would retrace the *entire* Galactic graph (transform, its
        ``jacfwd`` log-det Jacobian, and the histogram/CMD evaluation) -- a
        multi-second recompile -- again and again.  Rounding the batch up to
        the next power of two bounds the number of distinct shapes to
        ``~log2(max)`` (each compiled once and reused for the whole run) while
        keeping the padding overhead below 2x.  Padded rows are forced invalid
        and sliced off, so they never perturb a real row's density or weights.
        """
        import numpy as np

        n = int(theta.shape[0])
        bucket = 1 << (n - 1).bit_length() if n > 1 else 1
        compiled = self._ensure_joint_compiled()
        if bucket == n:
            totals, weights = compiled(theta, theta_star, magnitude_samples, node_valid)
            totals.block_until_ready()
            return np.asarray(totals, dtype=float), np.asarray(weights)
        theta_p = self._pad_axis0(theta, bucket)
        star_p = self._pad_axis0(theta_star, bucket)
        valid_p = self._pad_axis0(node_valid, bucket).at[n:].set(False)
        mags_p = (
            None
            if magnitude_samples is None
            else {
                band: self._pad_axis0(value, bucket)
                for band, value in magnitude_samples.items()
            }
        )
        totals, weights = compiled(theta_p, star_p, mags_p, valid_p)
        totals.block_until_ready()
        return (
            np.asarray(totals[:n], dtype=float),
            np.asarray(weights[:n]),
        )

    def _evaluate_explicit_theta_star_batch(self, values, contexts):
        """Pointwise ``log_density`` at ``thS = exp(values[theta_star_param])``."""
        if callable(self.context_factory) or callable(self.magnitudes_factory):
            return [self.evaluate(row, ctx) for row, ctx in zip(values, contexts)]
        import jax.numpy as jnp
        import numpy as np

        theta_star = np.asarray(
            [self._theta_star_value(row) for row in values], dtype=float
        )
        finite = np.isfinite(theta_star)
        safe = np.where(finite, theta_star, 1.0)
        theta = jnp.asarray([[row[name] for name in self.names] for row in values])
        # is_valid is applied inside the compiled function, at the same thS.
        totals, _ = self._run_joint_padded(
            theta,
            jnp.asarray(safe)[:, None],
            None,
            jnp.ones((len(values), 1), dtype=bool),
        )
        totals = np.asarray(totals, dtype=float)
        totals[~finite] = float("-inf")
        return totals.tolist()

    def _evaluate_theta_star_batch(self, values, contexts):
        if callable(self.context_factory) or callable(self.magnitudes_factory):
            raise TypeError(
                "JIT theta_star integration requires fixed Galactic context and magnitudes"
            )
        import jax.numpy as jnp
        import numpy as np

        theta = jnp.asarray(
            [[row[name] for name in self.names] for row in values]
        )
        theta_star = jnp.asarray(
            np.stack([ctx.artifacts["theta_star_samples"] for ctx in contexts])
        )
        node_valid = jnp.asarray(np.stack([
            ctx.artifacts.get(
                "source_node_valid",
                np.ones_like(ctx.artifacts["theta_star_samples"], dtype=bool),
            )
            for ctx in contexts
        ]))
        # Colours produced by a source-photometry relation vary per Sobol node
        # and must travel with the theta-star draw they were computed from;
        # a fixed galactic_prior(magnitudes=...) mapping would contradict them.
        has_dynamic_magnitudes = all(
            "source_magnitude_samples" in ctx.artifacts for ctx in contexts
        )
        if has_dynamic_magnitudes and self.magnitudes_factory is not None:
            raise ValueError(
                "dynamic source magnitudes from theta_star cannot be combined "
                "with galactic_prior(magnitudes=...)"
            )
        magnitude_samples = None
        if has_dynamic_magnitudes:
            bands = tuple(contexts[0].artifacts["source_magnitude_samples"])
            if any(
                tuple(ctx.artifacts["source_magnitude_samples"]) != bands
                for ctx in contexts
            ):
                raise ValueError(
                    "theta_star batch requires consistent source-magnitude bands"
                )
            magnitude_samples = {
                band: jnp.asarray(np.stack([
                    ctx.artifacts["source_magnitude_samples"][band]
                    for ctx in contexts
                ]))
                for band in bands
            }
        totals, weight_values = self._run_joint_padded(
            theta, theta_star, magnitude_samples, node_valid
        )
        for index, context in enumerate(contexts):
            context.artifacts["theta_star_log_weights"] = weight_values[index]
        return np.asarray(totals, dtype=float).tolist()

    def sample_physical(self, values, evaluation_context, rng=None):
        sample = getattr(self.provider, "sample_physical", None)
        if sample is None:
            transform = getattr(self.provider, "to_physical", None)
            if transform is None:
                return {}
            sample = transform
        theta, context, magnitudes = self._arguments(values, evaluation_context)
        theta_samples = evaluation_context.artifacts.get("theta_star_samples")
        selected_index = None
        if theta_samples is not None:
            import numpy as np

            weights = np.asarray(
                evaluation_context.artifacts.get("theta_star_log_weights"), dtype=float
            )
            finite = np.isfinite(weights)
            if not np.any(finite):
                raise ValueError("theta_star conditional distribution has zero probability")
            peak = np.max(weights[finite])
            probability = np.where(finite, np.exp(weights - peak), 0.0)
            probability /= probability.sum()
            generator = np.random.default_rng() if rng is None else rng
            index = int(generator.choice(len(theta_samples), p=probability))
            selected_index = index
            context = {} if context is None else dict(context)
            context["thS"] = float(theta_samples[index])
            if "source_magnitude_samples" in evaluation_context.artifacts:
                magnitudes = {
                    name: float(samples[index])
                    for name, samples in evaluation_context.artifacts[
                        "source_magnitude_samples"
                    ].items()
                }
        kwargs = {"context": context}
        if magnitudes is not None:
            kwargs["magnitudes"] = magnitudes
        if getattr(self.provider, "sample_physical", None) is not None:
            if self.joint:
                kwargs["joint"] = True
            if rng is not None:
                kwargs["rng"] = rng
        result = sample(theta, **kwargs)
        if isinstance(result, Mapping):
            result = dict(result)
            if theta_samples is not None:
                result["thetaS"] = context["thS"]
                for name, flux in evaluation_context.artifacts[
                    "theta_star_fluxes"
                ].items():
                    result[f"Fs_{name}"] = float(flux["Fs"][selected_index])
                    result[f"Fb_{name}"] = float(flux["Fb"][selected_index])
            elif self.theta_star_param is not None:
                result["thetaS"] = context["thS"]
            return result
        names = ("ML", "DL", "DS", "mu_N", "mu_E")
        return dict(zip(names, result))

    def sample_physical_batch(self, values, contexts, rng=None):
        shared = getattr(self.provider, "log_density_and_physical", None)
        if shared is None or callable(self.context_factory) or callable(self.magnitudes_factory):
            return [
                self.sample_physical(row, context, rng=rng)
                for row, context in zip(values, contexts)
            ]
        import jax
        import jax.numpy as jnp
        import numpy as np

        generator = np.random.default_rng() if rng is None else rng
        theta = jnp.asarray([[row[name] for name in self.names] for row in values])
        uniforms = jnp.asarray(generator.random((len(values), 2)))
        base_context = {} if self.context_factory is None else dict(self.context_factory)
        magnitudes = self.magnitudes_factory
        theta_star = []
        selected_indices = []
        selected_magnitudes = None
        explicit = self.theta_star_param is not None
        has_theta_star = not explicit and all(
            "theta_star_samples" in context.artifacts for context in contexts
        )
        if explicit:
            theta_star = jnp.asarray(
                [self._theta_star_value(row) for row in values]
            )
        elif has_theta_star:
            for context in contexts:
                samples = np.asarray(context.artifacts["theta_star_samples"])
                weights = np.asarray(context.artifacts["theta_star_log_weights"])
                finite = np.isfinite(weights)
                peak = np.max(weights[finite])
                probability = np.where(finite, np.exp(weights - peak), 0.0)
                probability /= probability.sum()
                selected = int(generator.choice(len(samples), p=probability))
                selected_indices.append(selected)
                theta_star.append(samples[selected])
            theta_star = jnp.asarray(theta_star)
            if all(
                "source_magnitude_samples" in context.artifacts
                for context in contexts
            ):
                bands = tuple(contexts[0].artifacts["source_magnitude_samples"])
                selected_magnitudes = {
                    band: jnp.asarray([
                        context.artifacts["source_magnitude_samples"][band][selected]
                        for context, selected in zip(contexts, selected_indices)
                    ])
                    for band in bands
                }
        use_theta_star = explicit or has_theta_star

        cache_key = (bool(use_theta_star), selected_magnitudes is not None, self.joint)
        if self._physical_compiled is None or self._physical_compiled[0] != cache_key:
            def evaluate(row, uniform, theta_s=None, source_magnitudes=None):
                current = dict(base_context)
                if theta_s is not None:
                    current["thS"] = theta_s
                kwargs = {"uniforms": uniform, "context": current}
                if self.joint:
                    kwargs["joint"] = True
                current_magnitudes = (
                    source_magnitudes if source_magnitudes is not None else magnitudes
                )
                if current_magnitudes is not None:
                    kwargs["magnitudes"] = current_magnitudes
                _, physical = shared(row, **kwargs)
                return physical

            if use_theta_star and selected_magnitudes is not None:
                compiled = jax.jit(jax.vmap(evaluate))
            elif use_theta_star:
                compiled = jax.jit(jax.vmap(
                    lambda row, uniform, theta_s: evaluate(row, uniform, theta_s, None)
                ))
            else:
                compiled = jax.jit(jax.vmap(lambda row, uniform: evaluate(row, uniform)))
            self._physical_compiled = (cache_key, compiled)
        compiled = self._physical_compiled[1]
        if use_theta_star and selected_magnitudes is not None:
            result = compiled(theta, uniforms, theta_star, selected_magnitudes)
        elif use_theta_star:
            result = compiled(theta, uniforms, theta_star)
        else:
            result = compiled(theta, uniforms)
        leaves = jax.tree_util.tree_leaves(result)
        if leaves:
            leaves[0].block_until_ready()
        if isinstance(result, Mapping):
            arrays = {name: np.asarray(item) for name, item in result.items()}
        else:
            names = ("ML", "DL", "DS", "mu_N", "mu_E")
            arrays = {name: np.asarray(item) for name, item in zip(names, result)}
        rows = [
            {name: float(item[index]) for name, item in arrays.items()}
            for index in range(len(values))
        ]
        if use_theta_star:
            for row_index, (row, value) in enumerate(zip(rows, np.asarray(theta_star))):
                row["thetaS"] = float(value)
                if not has_theta_star:
                    continue
                fluxes = contexts[row_index].artifacts["theta_star_fluxes"]
                selected = selected_indices[row_index]
                for name, flux in fluxes.items():
                    row[f"Fs_{name}"] = float(flux["Fs"][selected])
                    row[f"Fb_{name}"] = float(flux["Fb"][selected])
        return rows


class Reparameterization:
    """Replace one or more physical parameters with local sampling coordinates."""

    def __init__(self, model, targets):
        self._model = model
        self.targets = tuple(targets)
        self.parameters: list[_Parameter] = []
        self.transform_fn = None
        self.log_jacobian_fn = None

    def param(self, name, prior, *, transform=None):
        if any(item.name == name for item in self.parameters):
            raise ValueError(f"duplicate reparameterization parameter {name!r}")
        selected = transform or _default_transform(prior)
        self.parameters.append(_Parameter(str(name), prior, resolve_transform(selected)))
        self._model._invalidate()
        return self

    def transform(self, fn):
        if not callable(fn):
            raise TypeError("reparameterization transform must be callable")
        self.transform_fn = fn
        self._model._invalidate()
        return fn

    def log_jacobian(self, fn):
        if not callable(fn):
            raise TypeError("reparameterization Jacobian must be callable")
        self.log_jacobian_fn = fn
        return fn

    def validate(self):
        if not self.parameters:
            raise RuntimeError("model.reparam(): register at least one param()")
        if self.transform_fn is None:
            raise RuntimeError("model.reparam(): call transform() before evaluation")


class Model:
    """A composable posterior that directly satisfies the moasarc Problem API.

    Parameters are registered in physical space.  ``log_prob`` accepts the
    optimizer-space vector exposed by :attr:`optimizer_bounds`.

    Supplying an event selects the per-position ``auto`` magnification engine
    unless ``engine='lcbinint'`` or ``engine='vbm'`` is requested explicitly.
    The older duck-typed ``light_curve=...`` boundary remains available.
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
        if event_or_data is not None:
            if event is not None or data is not None:
                raise TypeError("event_or_data cannot be combined with event or data")
            event_or_data = event_or_data
        else:
            supplied = [item for item in (event, data) if item is not None]
            if len(supplied) > 1:
                raise TypeError("provide only one of event or data")
            event_or_data = supplied[0] if supplied else None
        if light_curve is not None and engine is not None:
            raise TypeError("provide engine or light_curve, not both")
        if engine is None and light_curve is None and event_or_data is not None:
            engine = "auto"
        if numerics is not None:
            from .physics import Numerics

            if not isinstance(numerics, Numerics):
                raise TypeError("numerics must be a moasarc.Numerics instance")
        if isinstance(engine, str):
            if event_or_data is None:
                raise TypeError("named magnification engine requires event or data")
            from .backends import create_engine

            light_curve = create_engine(
                engine,
                event=event_or_data,
                physics=physics,
                options=None if numerics is None else numerics._engine_options(),
            )
            engine = None
        elif physics is not None or numerics is not None:
            raise TypeError(
                "physics/numerics require a named magnification engine"
            )

        self._parameters: list[_Parameter] = []
        self._fixed: dict[str, Any] = {}
        self._reparams: list[Reparameterization] = []
        self._guards: list[Callable] = []
        self._terms: list[Any] = []
        self._galactic_terms: list[_GalacticTerm] = []
        self._theta_star_term = None
        self._pending_light_curve = light_curve
        self._pending_data = event_or_data
        self.numerics = numerics
        self._layout_cache = None
        if engine is not None:
            self.add_engine(engine)

    def _invalidate(self):
        self._layout_cache = None

    @property
    def magnification_engine(self):
        """The configured private engine adapter, for read-only diagnostics."""
        return self._pending_light_curve

    def engine_diagnostics(self, *, reset=False):
        """Return aggregate magnification routing counters when available."""
        diagnostics = getattr(self._pending_light_curve, "diagnostics", None)
        if diagnostics is None:
            return {}
        return diagnostics(reset=reset)

    def param(self, name, prior, *, transform=None):
        name = str(name)
        if prior is None:
            raise ValueError(f"model.param({name!r}) requires an explicit prior")
        if name == "flux_all":
            names = self.dataset_names
            if not names:
                raise RuntimeError("flux_all requires a configured light-curve dataset")
            for dataset_name in names:
                self.param(f"Fs_{dataset_name}", prior, transform=transform)
                self.param(f"Fb_{dataset_name}", prior, transform=transform)
            return self
        if name in self._fixed or any(item.name == name for item in self._parameters):
            raise ValueError(f"duplicate parameter {name!r}")
        reparam_targets = {target for block in self._reparams for target in block.targets}
        if name in reparam_targets:
            raise ValueError(
                f"parameter {name!r} is already reparameterized (target of model.reparam())"
            )
        selected = transform or _default_transform(prior)
        self._parameters.append(_Parameter(name, prior, resolve_transform(selected)))
        self._invalidate()
        return self

    def fixed(self, name, value):
        name = str(name)
        if any(item.name == name for item in self._parameters):
            raise ValueError(f"sampled parameter {name!r} cannot also be fixed")
        self._fixed[name] = value
        return self

    def reparam(self, targets):
        if isinstance(targets, str):
            targets = (targets,)
        targets = tuple(str(name) for name in targets)
        if not targets:
            raise ValueError("model.reparam() requires at least one target")
        occupied = {target for block in self._reparams for target in block.targets}
        overlap = sorted(set(targets) & occupied)
        if overlap:
            raise ValueError("parameter(s) already reparameterized: " + ", ".join(overlap))
        plain = {item.name for item in self._parameters}
        overlap = sorted(set(targets) & plain)
        if overlap:
            raise ValueError(
                "parameter(s) already registered via model.param(): " + ", ".join(overlap)
            )
        block = Reparameterization(self, targets)
        self._reparams.append(block)
        self._invalidate()
        return block

    def guard(self, fn):
        if not callable(fn):
            raise TypeError("guard must be callable")
        self._guards.append(fn)
        return fn

    def prior(self, fn=None, *, priority=10):
        if fn is None:
            return lambda decorated: self.prior(decorated, priority=priority)
        self._terms.append(
            _CallableTerm(fn, priority=priority, label="prior", kind="prior")
        )
        return fn

    def likelihood(self, arg=None, *, priority=100, context=False, **options):
        if context and arg is None:
            return lambda decorated: self.likelihood(
                decorated, priority=priority, context=True
            )
        if arg is None:
            arg = "gaussian"
        if isinstance(arg, str):
            if self._pending_light_curve is None or self._pending_data is None:
                raise RuntimeError(
                    "named likelihood requires Model(light_curve=..., data/event=...)"
                )
            from .lightcurve import LightCurveLikelihood

            component = LightCurveLikelihood(
                self._pending_light_curve,
                self._pending_data,
                distribution=arg,
                **options,
            )
            self._terms.append(
                _ObjectTerm(
                    component,
                    priority=priority,
                    label="light_curve_likelihood",
                    kind="likelihood",
                )
            )
            return self
        if not callable(arg):
            return self.add_engine(arg, priority=priority)
        term = _CallableTerm(arg, priority=priority, label="likelihood", kind="likelihood")
        self._terms.append(term)
        return arg

    def add_engine(self, engine, *, priority=100):
        self._terms.append(_ObjectTerm(engine, priority=priority, kind="likelihood"))
        return engine

    def galactic_prior(
        self,
        provider,
        *,
        context=None,
        magnitudes=None,
        names=None,
        joint=False,
        priority=None,
    ):
        theta_star_term = self._theta_star_term
        explicit_theta_star = getattr(theta_star_term, "mode", None) == "explicit"
        if priority is None and theta_star_term is not None and not explicit_theta_star:
            priority = 200
        term = _GalacticTerm(
            provider,
            names=names,
            context=context,
            magnitudes=magnitudes,
            joint=joint,
            priority=priority,
        )
        if explicit_theta_star:
            term.theta_star_param = theta_star_term.param
        self._terms.append(term)
        self._galactic_terms.append(term)
        return term

    def theta_star(
        self,
        fn=None,
        *,
        samples=256,
        seed=0,
        jit=True,
        mode="quadrature",
        param="log_thetaS",
    ):
        """Couple a flux-derived theta-star relation to the Galactic prior.

        The callable receives a flux pytree and returns
        ``(log(theta_star), log_sigma)`` using ``jax.numpy`` operations. In
        quadrature mode it may additionally return a mapping of calibrated
        apparent magnitudes; each band array then has the same walker x
        Sobol-node shape and is passed to the Galactic prior alongside the
        theta-star draw computed from the same flux draw (see
        :meth:`source_physical_prior`). Flux conditionals and theta-star
        scatter share one deterministic Sobol axis.

        ``mode='quadrature'`` (default) marginalizes theta-star per
        evaluation: source fluxes are drawn from the per-dataset linear-flux
        conditionals, pushed through ``fn``, and the Galactic term averages
        its joint density over the resulting lognormal theta-star draws.

        ``mode='explicit'`` instead samples ``log(theta*)`` as an explicit
        model parameter named ``param``.  Register that parameter yourself
        with a zero-density prior — ``model.param(param, moasarc.Flat(lo,
        hi))`` — so the coordinate contributes no prior or Jacobian factor of
        its own; its density is supplied exactly once, by this term's
        flux-conditional relation density ``log E_{Fs}[Normal(log theta*;
        fn(Fs))]`` plus the Galactic term's pointwise density at ``thS =
        exp(log theta*)``.  The joint target's marginal over ``log(theta*)``
        equals the quadrature-mode target (same integral, restructured), the
        per-evaluation Sobol pushforward and artifacts plumbing disappear
        from the Galactic side, and the theta-star posterior is obtained
        directly as particles.  The relation's ``log_sigma`` must be strictly
        positive in this mode (a zero-width relation is a delta function in
        the sampled coordinate); ``samples`` only controls the flux-conditional
        average inside the relation density and, as in quadrature mode, is
        irrelevant when the flux conditional is degenerate.
        """
        if fn is None:
            return lambda decorated: self.theta_star(
                decorated, samples=samples, seed=seed, jit=jit, mode=mode, param=param
            )
        if self._theta_star_term is not None:
            raise RuntimeError("theta_star is already configured")
        mode = str(mode)
        if mode not in {"quadrature", "explicit"}:
            raise ValueError("theta_star mode must be 'quadrature' or 'explicit'")
        if mode == "explicit":
            term = _ThetaStarExplicitTerm(
                fn, samples=samples, seed=seed, jit=jit, param=param
            )
            self._theta_star_term = term
            self._terms.append(term)
            for galactic in self._galactic_terms:
                galactic.theta_star_param = term.param
            return fn
        term = _ThetaStarTerm(fn, samples=samples, seed=seed, jit=jit)
        self._theta_star_term = term
        self._terms.append(term)
        for galactic in self._galactic_terms:
            galactic.priority = max(galactic.priority, 200)
        return fn

    def source_physical_prior(
        self,
        provider,
        relation,
        *,
        context=None,
        names=None,
        samples=256,
        seed=0,
        jit=True,
        priority=None,
    ):
        """Register one joint flux, source-photometry, theta-star and Galactic integral.

        ``relation(fluxes)`` returns
        ``(log_theta_star, sigma_log_theta, magnitudes)``.  Because those
        magnitudes are latent flux variables rather than fixed conditioning
        data, the provider's *joint* source-photometry density is used
        (``log_joint_density``), and the magnitude mapping is evaluated at
        every flux/Sobol node so its colours cannot drift from the theta-star
        draw they share.  Use :meth:`galactic_prior` directly when the source
        magnitudes are fixed data instead.
        """
        if self._theta_star_term is not None:
            raise RuntimeError("source_physical_prior cannot follow theta_star")
        self.theta_star(relation, samples=samples, seed=seed, jit=jit)
        return self.galactic_prior(
            provider,
            context=context,
            names=names,
            joint=True,
            priority=priority,
        )

    def theta_star_pushforward(self, theta):
        """Flux conditionals and theta-star pushforward draws at ``theta``.

        Public hook for LAPS proposal construction (H2-2,
        ``FluxConditionalBlock``): evaluates every term registered before the
        theta-star term (populating the likelihood's flux artifacts) and
        returns a dict with ``fluxes`` and ``conditionals`` (per-dataset
        ``mean``/``scale``/``df``), the deterministic Sobol ``flux_draws``,
        the per-draw relation moments ``log_centers``/``log_sigmas``, and the
        implied ``log_theta_star`` pushforward draws.  Works identically in
        both theta-star modes.
        """
        if self._theta_star_term is None:
            raise RuntimeError(
                "theta_star_pushforward requires model.theta_star(...)"
            )
        values, context, total = self._prepare(theta)
        if not math.isfinite(total):
            raise ValueError("cannot build a theta_star pushforward at an invalid position")
        for term in sorted(self._terms, key=lambda item: item.priority):
            if term is self._theta_star_term:
                break
            total += float(term.evaluate(values, context))
            if not math.isfinite(total):
                raise ValueError(
                    "cannot build a theta_star pushforward at zero posterior density"
                )
        return self._theta_star_term.pushforward(context)

    @property
    def dataset_names(self):
        if self._pending_data is None:
            return []
        from .lightcurve import datasets_from

        return [dataset.name for dataset in datasets_from(self._pending_data)]

    def _layout(self):
        if self._layout_cache is not None:
            return self._layout_cache
        targets = {target for block in self._reparams for target in block.targets}
        layout = [item for item in self._parameters if item.name not in targets]
        for block in self._reparams:
            block.validate()
            layout.extend(block.parameters)
        names = [item.name for item in layout]
        if len(names) != len(set(names)):
            raise ValueError("sampled parameter names must be unique")
        self._layout_cache = layout
        return layout

    @property
    def param_names(self):
        return [item.name for item in self._layout()]

    @property
    def transforms(self):
        return [getattr(item.transform, "name", type(item.transform).__name__) for item in self._layout()]

    @property
    def _sample_transforms(self):
        return self.transforms

    @property
    def optimizer_bounds(self):
        result = []
        for item in self._layout():
            lower, upper = item.prior.bounds()
            result.append((item.transform.forward(lower), item.transform.forward(upper)))
        return result

    def n_params(self):
        return len(self._layout())

    @property
    def dimension(self):
        return self.n_params()

    def _decode(self, theta):
        theta = list(theta)
        layout = self._layout()
        if len(theta) != len(layout):
            raise ValueError(f"theta has {len(theta)} values; expected {len(layout)}")
        sampled = {}
        total = 0.0
        for coordinate, item in zip(theta, layout):
            value = item.transform.inverse(coordinate)
            sampled[item.name] = value
            total += float(item.prior.log_prob(value))
            total += float(item.transform.log_abs_det_jacobian(coordinate))
            if not math.isfinite(total):
                return sampled, float(total)

        values = dict(self._fixed)
        targets = {target for block in self._reparams for target in block.targets}
        for item in self._parameters:
            if item.name not in targets:
                values[item.name] = sampled[item.name]
        for block in self._reparams:
            local = {item.name: sampled[item.name] for item in block.parameters}
            transformed = block.transform_fn(**local)
            if not isinstance(transformed, Mapping):
                raise TypeError("model.reparam().transform must return a mapping")
            missing = [name for name in block.targets if name not in transformed]
            if missing:
                raise RuntimeError(
                    "model.reparam().transform did not return target(s): "
                    + ", ".join(missing)
                )
            values.update(transformed)
            if block.log_jacobian_fn is not None:
                total += float(block.log_jacobian_fn(**local))
        return values, float(total)

    def physical_values(self, theta):
        return self._decode(theta)[0]

    def _prepare(self, theta):
        values, total = self._decode(theta)
        context = EvaluationContext(values)
        if not math.isfinite(total):
            return values, context, total
        for guard in self._guards:
            if not bool(_invoke(guard, values, context)):
                return values, context, float("-inf")
        return values, context, total

    def _accumulate_terms(self, theta, components=None, kinds=None):
        """Shared accumulation loop behind log_prob and log_prob_components.

        When ``components`` or ``kinds`` is a dict it receives the per-label
        or per-kind breakdown as a side effect.  The running total performs
        exactly the same floating point operations in the same order
        regardless of whether a breakdown is recorded, so all entry points
        return bit-identical values.
        """
        values, context, total = self._prepare(theta)
        if components is not None:
            components["prior_and_jacobian"] = float(total)
        if kinds is not None:
            kinds["prior"] = float(total)
        if not math.isfinite(total):
            return total
        for term in sorted(self._terms, key=lambda item: item.priority):
            contribution = float(term.evaluate(values, context))
            total += contribution
            if components is not None:
                # Distinct terms may legitimately share a label (e.g. two
                # galactic_prior terms); accumulate instead of overwriting.
                components[term.label] = components.get(term.label, 0.0) + contribution
            if kinds is not None:
                kind = getattr(term, "kind", None) or "other"
                kinds[kind] = kinds.get(kind, 0.0) + contribution
            if not math.isfinite(total):
                return float(total)
        return float(total)

    def log_prob(self, theta):
        return self._accumulate_terms(theta)

    def log_prob_components(self, theta):
        """Return ``{'prior_and_jacobian': ..., <term.label>: ..., 'total': ...}``.

        ``'prior_and_jacobian'`` is the parameter-prior plus transform-Jacobian
        subtotal computed before any term runs; each remaining key is one
        term's contribution, keyed by its label.  ``'total'`` equals
        ``log_prob(theta)`` exactly (same accumulation order, same rounding).
        When the prior/guard stage already rejects ``theta`` the dict contains
        only the two required keys, and when a term drives the running total
        non-finite that term's contribution is recorded and iteration stops,
        mirroring ``log_prob``'s early exits.
        """
        components: dict[str, float] = {}
        components["total"] = self._accumulate_terms(theta, components)
        return components

    def log_prob_component_breakdown(self, theta):
        """Return per-label and per-kind log-probability contributions.

        The first return value has the same shape and semantics as
        :meth:`log_prob_components`.  The second groups the parameter prior
        and transform Jacobian under ``"prior"`` and groups model terms by
        their declared kind (currently ``"prior"`` or ``"likelihood"``).
        Keeping this grouping separate from labels is necessary because
        distinct terms may legitimately share a display label.
        """
        components: dict[str, float] = {}
        kinds: dict[str, float] = {}
        total = self._accumulate_terms(theta, components, kinds)
        components["total"] = total
        return components, kinds

    def log_prob_batch(self, theta_batch):
        rows = list(theta_batch)
        prepared = [self._prepare(theta) for theta in rows]
        totals = [item[2] for item in prepared]
        for term in sorted(self._terms, key=lambda item: item.priority):
            active = [index for index, value in enumerate(totals) if math.isfinite(value)]
            if not active:
                break
            values = [prepared[index][0] for index in active]
            contexts = [prepared[index][1] for index in active]
            batch_fn = getattr(term, "evaluate_batch", None)
            additions = (
                batch_fn(values, contexts)
                if batch_fn is not None
                else [term.evaluate(row, ctx) for row, ctx in zip(values, contexts)]
            )
            if len(additions) != len(active):
                raise RuntimeError(f"component {term.label!r} returned the wrong batch size")
            for index, addition in zip(active, additions):
                totals[index] += float(addition)
        return [float(value) for value in totals]

    def residuals(self, theta):
        values, context, total = self._prepare(theta)
        if not math.isfinite(total):
            return []
        for term in sorted(self._terms, key=lambda item: item.priority):
            component = getattr(term, "component", None)
            residuals = getattr(component, "residuals", None)
            if residuals is not None:
                return residuals(values, context=context)
            term.evaluate(values, context)
        raise RuntimeError("this model has no residual-producing component")

    @property
    def n_data(self):
        for term in self._terms:
            component = getattr(term, "component", None)
            datasets = getattr(component, "datasets", None)
            if datasets is not None:
                return sum(len(dataset.time) for dataset in datasets)
        return 0

    def fluxes(self, theta):
        values, context, total = self._prepare(theta)
        if not math.isfinite(total):
            return {}
        for term in sorted(self._terms, key=lambda item: item.priority):
            total += float(term.evaluate(values, context))
            if context.fluxes or not math.isfinite(total):
                return context.fluxes
        return {}

    def sample_physical(self, theta, *, rng=None):
        values, context, total = self._prepare(theta)
        if not math.isfinite(total):
            raise ValueError("cannot draw physical values for an invalid position")
        for term in sorted(self._terms, key=lambda item: item.priority):
            total += float(term.evaluate(values, context))
            if not math.isfinite(total):
                raise ValueError("cannot draw physical values at zero posterior density")
        result = dict(values)
        for term in self._galactic_terms:
            result.update(term.sample_physical(values, context, rng=rng))
        return result

    def sample_physical_batch(self, theta_batch, *, rng=None):
        rows = list(theta_batch)
        prepared = [self._prepare(theta) for theta in rows]
        totals = [item[2] for item in prepared]
        for term in sorted(self._terms, key=lambda item: item.priority):
            active = [index for index, value in enumerate(totals) if math.isfinite(value)]
            if len(active) != len(rows):
                raise ValueError("cannot draw physical values for invalid positions")
            values = [prepared[index][0] for index in active]
            contexts = [prepared[index][1] for index in active]
            batch_fn = getattr(term, "evaluate_batch", None)
            additions = (
                batch_fn(values, contexts)
                if batch_fn is not None
                else [term.evaluate(row, ctx) for row, ctx in zip(values, contexts)]
            )
            for index, addition in zip(active, additions):
                totals[index] += float(addition)
        if not all(math.isfinite(value) for value in totals):
            raise ValueError("cannot draw physical values at zero posterior density")
        result = [dict(item[0]) for item in prepared]
        for term in self._galactic_terms:
            physical = term.sample_physical_batch(
                [item[0] for item in prepared], [item[1] for item in prepared], rng=rng
            )
            for row, extra in zip(result, physical):
                row.update(extra)
        return result

    # Compatibility hooks used by the old lcbinint sampler orchestration.
    def validate(self):
        self._layout()

    def has_reparams(self):
        return bool(self._reparams)

    def has_py_extras(self):
        return True

    def _sampling_adapter(self):
        return self


def _first_method(obj, *names):
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _default_transform(prior):
    selected = getattr(prior, "optimizer_transform", None)
    if selected is not None:
        return selected
    # Accept prior objects from the full-featured lcbinint API without
    # importing lcbinint or coupling to its extension type.
    label = type(prior).__name__
    name = getattr(prior, "name", None)
    if callable(name):
        name = name()
    if label == "LogUniform" or name == "LogUniform":
        return "log"
    return "identity"


def _invoke(fn, values, context):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**values)
    kwargs = {}
    accepts_extra = any(
        item.kind == inspect.Parameter.VAR_KEYWORD
        for item in signature.parameters.values()
    )
    if accepts_extra:
        kwargs.update(values)
    else:
        kwargs.update({name: values[name] for name in signature.parameters if name in values})
    if "context" in signature.parameters:
        kwargs["context"] = context
    return fn(**kwargs)


def _invoke_component(fn, values, context):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(values)
    parameters = signature.parameters
    if "context" in parameters:
        return fn(values, context=context)
    return fn(values)


def _resolve_factory(factory, values, context):
    if factory is None or not callable(factory):
        return factory
    try:
        signature = inspect.signature(factory)
        if len(signature.parameters) >= 2:
            return factory(dict(values), context)
    except (TypeError, ValueError):
        pass
    return factory(dict(values))


__all__ = ["EvaluationContext", "Model", "Reparameterization"]
