"""Reproducible microbenchmarks for moasarc's compiled hot paths."""

from __future__ import annotations

import argparse
import time

import numpy as np

import moasarc
from moasarc._moasarc import native


def best_time(fn, repeats):
    return min(_one(fn) for _ in range(repeats))


def _one(fn):
    begin = time.perf_counter()
    fn()
    return time.perf_counter() - begin


def benchmark_flux(repeats):
    rng = np.random.default_rng(7)
    magnification = rng.uniform(0.8, 4.0, (64, 1000))
    error = rng.uniform(0.01, 0.1, 1000)
    flux = 120.0 * magnification[0] + 5.0 + rng.normal(0.0, error)

    def compiled():
        native.light_curve_log_likelihood_batch(
            magnification, flux, error, "gaussian", "fit", 4.0
        )

    def scalar_reference():
        for row in magnification:
            weight = 1.0 / error**2
            design = np.column_stack((row, np.ones_like(row)))
            normal = design.T @ (weight[:, None] * design)
            rhs = design.T @ (weight * flux)
            source, blend = np.linalg.solve(normal, rhs)
            residual = (flux - source * row - blend) / error
            -0.5 * float(residual @ residual)

    native_time = best_time(compiled, repeats)
    reference_time = best_time(scalar_reference, max(1, repeats // 4))
    print(
        f"flux batch 64x1000: native={native_time*1e3:.3f} ms "
        f"reference={reference_time*1e3:.3f} ms "
        f"speedup={reference_time/native_time:.1f}x"
    )


def benchmark_diagnostics(repeats):
    rng = np.random.default_rng(11)
    samples = rng.normal(size=(2000, 64, 8))
    elapsed = best_time(
        lambda: native.integrated_autocorrelation_time(samples), repeats
    )
    print(f"tau 2000x64x8: native FFT={elapsed*1e3:.3f} ms")


def benchmark_jax(repeats):
    try:
        import jax.numpy as jnp
    except ImportError:
        print("JAX unavailable; skipping JIT benchmark")
        return
    component = moasarc.JaxComponent(
        lambda row: -0.5 * jnp.sum(row * row), [f"p{i}" for i in range(16)]
    )
    rows = [dict(zip(component.names, row)) for row in np.ones((64, 16))]
    component.log_likelihood_batch(rows)  # compile
    elapsed = best_time(lambda: component.log_likelihood_batch(rows), repeats)
    print(f"JAX posterior 64x16 (warm): {elapsed*1e3:.3f} ms")
    problem = moasarc.JaxProblem(
        lambda row: -0.5 * jnp.sum(row * row), [(-2.0, 2.0)] * 16
    ).warmup(batch_size=64)
    theta = np.ones((64, 16))
    elapsed = best_time(lambda: problem.log_prob_batch(theta), repeats)
    print(f"JAX full Problem 64x16 (warm): {elapsed*1e3:.3f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    benchmark_flux(args.repeats)
    benchmark_diagnostics(args.repeats)
    benchmark_jax(args.repeats)


if __name__ == "__main__":
    main()
