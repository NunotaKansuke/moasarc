"""Optional compiled posterior components."""

from __future__ import annotations


def as_jax_array(value, *, device=None):
    """Import a native array through DLPack without an intermediate copy."""
    import jax

    if hasattr(value, "__dlpack__"):
        result = jax.dlpack.from_dlpack(value)
    else:
        result = jax.numpy.asarray(value)
    return jax.device_put(result, device) if device is not None else result


class NativeMagnificationJaxBridge:
    """Zero-copy boundary from a native batch engine to eager JAX consumers.

    Native C++ evaluation cannot be traced inside ``jax.jit``; the returned
    JAX array can feed the compiled JAX/gapmoe stage immediately downstream.
    """

    def __init__(self, engine, *, device=None):
        if not hasattr(engine, "magnification_batch"):
            raise TypeError("engine must expose magnification_batch()")
        self.engine = engine
        self.device = device

    def magnification_batch(self, times, parameter_rows):
        native = self.engine.magnification_batch(times, parameter_rows)
        return as_jax_array(native, device=self.device)


class JaxComponent:
    """Turn a JAX scalar density into a JIT-compiled batch component.

    ``fn`` receives a one-dimensional array ordered by ``names``. Compilation
    is lazy, and the ensemble path executes one ``jit(vmap(fn))`` call.
    """

    def __init__(self, fn, names, *, jit=True):
        if not callable(fn):
            raise TypeError("JaxComponent fn must be callable")
        self.fn = fn
        self.names = tuple(names)
        if not self.names:
            raise ValueError("JaxComponent requires at least one parameter name")
        self.jit = bool(jit)
        self._scalar = None
        self._batch = None

    def _compile(self):
        if self._scalar is None:
            import jax

            self._scalar = jax.jit(self.fn) if self.jit else self.fn
            mapped = jax.vmap(self.fn)
            self._batch = jax.jit(mapped) if self.jit else mapped

    def log_likelihood(self, values):
        import jax.numpy as jnp

        self._compile()
        row = jnp.asarray([values[name] for name in self.names])
        result = self._scalar(row)
        result.block_until_ready()
        return float(result)

    def log_likelihood_batch(self, values):
        import jax.numpy as jnp
        import numpy as np

        self._compile()
        rows = jnp.asarray(
            [[row[name] for name in self.names] for row in values]
        )
        result = self._batch(rows)
        result.block_until_ready()
        return np.asarray(result, dtype=float).tolist()


class JaxProblem:
    """A zero-dictionary, fully JIT-compiled moasarc Problem.

    ``log_prob_fn`` receives optimizer-space theta. This is the lowest-overhead
    path for posteriors that can be expressed entirely in JAX, including a JAX
    magnification engine and gapmoe.
    """

    def __init__(self, log_prob_fn, bounds, *, names=None, transforms=None):
        if not callable(log_prob_fn):
            raise TypeError("log_prob_fn must be callable")
        self.optimizer_bounds = [tuple(map(float, pair)) for pair in bounds]
        if not self.optimizer_bounds or any(lo >= hi for lo, hi in self.optimizer_bounds):
            raise ValueError("JaxProblem requires valid finite bounds")
        dimension = len(self.optimizer_bounds)
        self.param_names = list(names or (f"param_{index}" for index in range(dimension)))
        self.transforms = list(transforms or ("identity" for _ in range(dimension)))
        if len(self.param_names) != dimension or len(self.transforms) != dimension:
            raise ValueError("names and transforms must match bounds")
        import jax

        self._scalar = jax.jit(log_prob_fn)
        self._batch = jax.jit(jax.vmap(log_prob_fn))

    @property
    def dimension(self):
        return len(self.optimizer_bounds)

    def n_params(self):
        return self.dimension

    def log_prob(self, theta):
        import jax.numpy as jnp

        value = self._scalar(jnp.asarray(theta))
        value.block_until_ready()
        return float(value)

    def log_prob_batch(self, theta):
        import jax.numpy as jnp
        import numpy as np

        values = self._batch(jnp.asarray(theta))
        values.block_until_ready()
        return np.asarray(values, dtype=float).tolist()

    def warmup(self, batch_size=64):
        """Compile scalar and fixed-shape ensemble executables eagerly."""
        import numpy as np

        center = np.asarray(
            [0.5 * (lower + upper) for lower, upper in self.optimizer_bounds]
        )
        self.log_prob(center)
        self.log_prob_batch(np.broadcast_to(center, (int(batch_size), self.dimension)))
        return self


__all__ = [
    "JaxComponent",
    "JaxProblem",
    "NativeMagnificationJaxBridge",
    "as_jax_array",
]
