"""Benchmark walker-count x worker-count scaling for ProcessPoolProblem.

Sweeps nwalkers and n_workers for each available magnification engine,
comparing a single-process Model.log_prob_batch call against the equivalent
ProcessPoolProblem call, so the break-even point where process/IPC overhead
outweighs concurrency gains for small batches is visible in the printed
table rather than assumed.
"""

from __future__ import annotations

import functools
import statistics
import time

import numpy as np

import moasarc


def median_ms(function, repeats=3):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(1.0e3 * (time.perf_counter() - start))
    return statistics.median(samples)


def build_model(*, engine, npoints=80):
    times = np.linspace(-0.3, 0.3, npoints)
    data = moasarc.LightCurveData(
        times, np.linspace(100.0, 101.0, npoints), np.ones(npoints),
        name="parallel-benchmark",
    )
    event = moasarc.Event("parallel-benchmark").add(data)
    model = moasarc.Model(engine=engine, event=event)
    model.param("t0", moasarc.Uniform(-0.05, 0.05))
    for name, value in {
        "tE": 1.0, "u0": 0.008, "alpha": 0.5, "s": 0.95, "q": 0.01, "rho": 0.01,
    }.items():
        model.fixed(name, value)
    model.likelihood("gaussian", flux="fit")
    return model


def main():
    for engine in moasarc.available_engines():
        for nwalkers in (8, 32, 128):
            factory = functools.partial(build_model, engine=engine)
            serial_model = factory()
            rows = [[value] for value in np.linspace(-0.04, 0.04, nwalkers)]
            serial_ms = median_ms(lambda: serial_model.log_prob_batch(rows))
            print(f"{engine}_nwalkers{nwalkers}_serial_ms={serial_ms:.3f}")
            for n_workers in (1, 4, 8, 16):
                pool = moasarc.ProcessPoolProblem(factory, n_workers=n_workers).warmup()
                parallel_ms = median_ms(lambda: pool.log_prob_batch(rows))
                pool.shutdown()
                speedup = serial_ms / parallel_ms if parallel_ms > 0 else float("nan")
                print(
                    f"{engine}_nwalkers{nwalkers}_workers{n_workers}_"
                    f"parallel_ms={parallel_ms:.3f} speedup={speedup:.2f}x"
                )


if __name__ == "__main__":
    main()
