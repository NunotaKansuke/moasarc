"""Benchmark scalar, parameter-batch, and fused lcbinint inference paths."""

from __future__ import annotations

import os
import statistics
import time

import numpy as np

import lcbinint
import moasarc


def median_ms(function, repeats=40):
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        values.append(1.0e3 * (time.perf_counter() - start))
    return statistics.median(values)


def main():
    curve = lcbinint.LightCurve()
    times = np.linspace(-2.0, 2.0, 500)
    rows = [
        {
            "t0": 0.002 * index,
            "tE": 20.0,
            "u0": 0.08 + 0.001 * index,
            "s": 1.25,
            "q": 0.03,
            "alpha": 0.4,
            "rho": 0.0,
        }
        for index in range(32)
    ]
    flux = 100.0 * curve(times, rows[0]) + 5.0
    error = np.ones_like(times)

    def scalar():
        return np.asarray([curve(times, row) for row in rows])

    def batch():
        return curve.magnification_batch(times, rows)

    def composed():
        magnification = batch()
        return moasarc._moasarc.native.light_curve_log_likelihood_batch(
            magnification, flux, error, "gaussian", "fit", 4.0, None, None
        )

    def fused():
        return curve.light_curve_log_likelihood_batch(
            times, flux, error, rows, "gaussian", "fit"
        )

    np.testing.assert_array_equal(scalar(), batch())
    for key, expected in composed().items():
        np.testing.assert_array_equal(fused()[key], expected)
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'runtime-default')}")
    print(f"scalar_ms={median_ms(scalar):.3f}")
    print(f"batch_ms={median_ms(batch):.3f}")
    print(f"fused_ms={median_ms(fused):.3f}")
    print(f"magnification_matrix_bytes_avoided={len(rows) * len(times) * 8}")


if __name__ == "__main__":
    main()
