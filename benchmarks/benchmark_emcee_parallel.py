"""Compare moasarc's batched process sampler with emcee's process pool.

Both paths evaluate the same lcbinint/VBM-backed moasarc Model.  emcee maps
one walker at a time, while ProcessPoolProblem sends balanced walker batches
to workers, so this measures the practical benefit of moasarc's batch API.
"""

from __future__ import annotations

import argparse
import functools
import multiprocessing
import time

import numpy as np

import moasarc

_emcee_model = None


def build_model(*, engine="auto", npoints=80):
    times = np.linspace(-0.3, 0.3, npoints)
    data = moasarc.LightCurveData(
        times, np.linspace(100.0, 101.0, npoints), np.ones(npoints),
        name="emcee-benchmark",
    )
    model = moasarc.Model(
        engine=engine, event=moasarc.Event("emcee-benchmark").add(data)
    )
    model.param("t0", moasarc.Uniform(-0.05, 0.05))
    for name, value in {
        "tE": 1.0, "u0": 0.008, "alpha": 0.5,
        "s": 0.95, "q": 0.01, "rho": 0.01,
    }.items():
        model.fixed(name, value)
    model.likelihood("gaussian", flux="fit")
    return model


def _emcee_init(factory):
    global _emcee_model
    _emcee_model = factory()


def _emcee_log_prob(theta):
    return _emcee_model.log_prob(theta)


def elapsed(function):
    start = time.perf_counter()
    result = function()
    return time.perf_counter() - start, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="auto", choices=moasarc.available_engines())
    parser.add_argument("--walkers", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--points", type=int, default=80)
    args = parser.parse_args()
    if args.walkers < 4 or args.walkers % 2:
        parser.error("--walkers must be even and at least 4")

    try:
        import emcee
    except ImportError as exc:
        raise SystemExit("install emcee to run this benchmark") from exc

    factory = functools.partial(build_model, engine=args.engine, npoints=args.points)
    rng = np.random.default_rng(12345)
    initial = rng.uniform(-0.04, 0.04, size=(args.walkers, 1))

    native_pool = moasarc.ProcessPoolProblem(factory, n_workers=args.workers).warmup()
    try:
        native_sampler = moasarc.sample.EnsembleSampler(
            nwalkers=args.walkers, seed=12345
        )
        native_seconds, native_chain = elapsed(
            lambda: native_sampler.run(native_pool, nsteps=args.steps)
        )
    finally:
        native_pool.shutdown()

    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, initializer=_emcee_init, initargs=(factory,)) as pool:
        emcee_sampler = emcee.EnsembleSampler(
            args.walkers, 1, _emcee_log_prob, pool=pool
        )
        emcee_seconds, _ = elapsed(
            lambda: emcee_sampler.run_mcmc(initial, args.steps, progress=False)
        )

    if not np.isfinite(native_chain.get_log_prob()).all():
        raise RuntimeError("moasarc sampler produced a non-finite log probability")
    print(f"engine={args.engine} walkers={args.walkers} steps={args.steps} workers={args.workers}")
    print(f"moasarc_process_batch_seconds={native_seconds:.3f}")
    print(f"emcee_process_pool_seconds={emcee_seconds:.3f}")
    print(f"speedup_vs_emcee={emcee_seconds / native_seconds:.2f}x")


if __name__ == "__main__":
    main()
