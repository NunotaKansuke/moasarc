"""Benchmark the native per-epoch lcbinint/VBM router.

Run from the build tree with both packages on PYTHONPATH. The benchmark uses a
finite-source caustic approach where the calibrated auto rule exercises both
integrators.
"""

from __future__ import annotations

import statistics
import time

import numpy as np

import moasarc


def median_ms(function, repeats=7):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(1.0e3 * (time.perf_counter() - start))
    return statistics.median(samples)


def main():
    times = np.linspace(-0.3, 0.3, 200)
    data = moasarc.LightCurveData(
        times, np.ones_like(times), np.ones_like(times), name="benchmark"
    )
    event = moasarc.Event("auto-benchmark").add(data)
    rows = [
        {
            "t0": 0.002 * index,
            "tE": 1.0,
            "u0": 0.008 + 0.0005 * index,
            "alpha": 0.5,
            "s": 0.95,
            "q": 0.01,
            "rho": 0.01,
        }
        for index in range(8)
    ]

    for mode in moasarc.available_engines():
        model = moasarc.Model(engine=mode, event=event)
        curve = model.magnification_engine.for_dataset(data)
        evaluate = lambda: curve.magnification_batch(times, rows)
        result = evaluate()
        if not np.isfinite(result).all():
            raise RuntimeError(f"{mode} returned a non-finite magnification")
        print(f"{mode}_ms={median_ms(evaluate):.3f}")
        diagnostics = model.engine_diagnostics()
        if diagnostics:
            print(f"{mode}_vbm_calls={diagnostics['vbm_calls']}")
            print(f"{mode}_vbm_failures={diagnostics['vbm_failures']}")


if __name__ == "__main__":
    main()
