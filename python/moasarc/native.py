"""Run an existing pure_cpp photometry configuration from the moasarc API."""

import csv
import io
import os
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class NativeNUTSResult:
    """Physical draws and diagnostics with axes (chain, draw)."""

    samples: dict[str, np.ndarray]
    extra_fields: dict[str, np.ndarray]
    log: str
    command: tuple[str, ...]


def _command(config, executable):
    binary = shutil.which(os.fspath(executable))
    if binary is None:
        raise FileNotFoundError(f"could not locate the pure_cpp driver {executable}")
    return str(Path(binary).resolve()), str(Path(config).resolve(strict=True))


def nuts(config, *, executable="purecpp_nuts", num_chains=1, num_warmup=1000,
         num_samples=1000, seed=0, **overrides):
    """Sample a pure_cpp config, preserving its physical priors and engine options."""
    counts = (num_chains, num_warmup, num_samples, seed)
    for value, minimum in zip(counts, (1, 0, 1, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError("chains and draws must be positive integers, warmup and seed nonnegative")
    command = (*_command(config, executable),
               *map(str, counts), *(f"{key}={value}" for key, value in overrides.items()))
    run = subprocess.run(command, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"pure_cpp exited with status {run.returncode}\n{run.stderr}")
    reader = csv.reader(io.StringIO(run.stdout))
    header = next(reader, [])
    if header[:2] != ["chain", "draw"] or "log_density" not in header:
        raise ValueError("unexpected native NUTS output header")
    data = np.asarray(list(reader), dtype=float)
    if data.shape != (num_chains * num_samples, len(header)):
        raise ValueError("incomplete native NUTS output")
    data = data.reshape(num_chains, num_samples, len(header))
    if not (np.all(data[:, :, 0] == np.arange(num_chains)[:, None]) and
            np.all(data[:, :, 1] == np.arange(num_samples))):
        raise ValueError("unexpected native NUTS chain/draw ordering")
    split = header.index("log_density")
    samples = {header[i]: data[:, :, i] for i in range(2, split)}
    extras = {header[i]: data[:, :, i] for i in range(split, len(header))}
    for name in ("diverging", "moved"):
        if name in extras:
            extras[name] = extras[name].astype(bool)
    for name in ("tree_depth", "num_steps"):
        extras[name] = extras[name].astype(int)
    return NativeNUTSResult(samples, extras, run.stderr, command)


class NativeTarget:
    """Live evaluator in the C++ driver's whitened coordinates."""

    def __init__(self, process, names):
        self._process = process
        self.physical_names = tuple(names)
        self.dimension = len(names)
        self.coordinate_names = tuple(f"w[{i}]" for i in range(self.dimension))

    def _request(self, operation, point, count):
        point = np.asarray(point, dtype=float)
        if point.shape != (self.dimension,) or not np.isfinite(point).all():
            raise ValueError("expected one finite native sampler-coordinate vector")
        if self._process.poll() is not None:
            raise RuntimeError("native target process is closed")
        self._process.stdin.write(operation + " " + " ".join(map(str, point)) + "\n")
        self._process.stdin.flush()
        values = np.asarray(self._process.stdout.readline().split(), dtype=float)
        if values.size != count:
            raise RuntimeError("incomplete response from native target")
        return values

    def value_and_grad(self, point):
        row = self._request("G", point, self.dimension + 1)
        return row[0], row[1:]

    def log_density(self, point):
        return self.value_and_grad(point)[0]

    def decode_samples(self, positions):
        rows = np.stack([self._request("X", p, self.dimension) for p in positions])
        return dict(zip(self.physical_names, rows.T))

    def svi(self, **options):
        """Fit the shared full-rank guide, starting in the native whitening chart."""
        from .variational import SVIConfig, _fit_gaussian

        import jax

        # The driver supplies exact first derivatives over its request pipe.
        # Keep a single serial host evaluation per NumPyro gradient call.
        def evaluate(point):
            shapes = (jax.ShapeDtypeStruct((), point.dtype),
                      jax.ShapeDtypeStruct(point.shape, point.dtype))

            def request(p):
                value, grad = self.value_and_grad(p)
                return np.asarray(value, dtype=p.dtype), np.asarray(grad, dtype=p.dtype)

            return jax.pure_callback(request, shapes, point, vmap_method="sequential")

        @jax.custom_vjp
        def log_density(point):
            return evaluate(point)[0]

        log_density.defvjp(evaluate, lambda grad, cotangent: (cotangent * grad,))
        return _fit_gaussian(
            self, np.zeros(self.dimension), np.eye(self.dimension), SVIConfig(**options),
            jax_log_density=log_density,
        )


@contextmanager
def target(config, *, executable="purecpp_nuts", **overrides):
    """Keep a native full target open for Fisher-chart diagnostics and SVI."""
    command = (*_command(config, executable), "--serve-target",
               *(f"{key}={value}" for key, value in overrides.items()))
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as process:
        try:
            header = process.stdout.readline().rstrip().split(",")
            if header[0] != "physical" or len(header) < 2:
                raise RuntimeError("driver failed to initialize --serve-target; see its stderr")
            yield NativeTarget(process, header[1:])
            process.stdin.close()
            if process.wait():
                raise RuntimeError("native target exited with an error")
        finally:
            if process.poll() is None:
                process.terminate()
