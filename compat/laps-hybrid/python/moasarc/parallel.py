"""Process-parallel walker evaluation.

Splits ``log_prob_batch`` across a persistent pool of worker processes.
Separate address spaces sidestep lcbinint's non-reentrant root solver and
moasarc's own single-instance VBM bridge state entirely -- no thread-safety
work in either is required for this to be correct, only real for the same
reason it never was.
"""

from __future__ import annotations

import multiprocessing
import math
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

_worker_model = None
_worker_factory_error = None
_worker_calibration = None
_worker_calibrated = False
_worker_initial_values = None
_worker_cpu_affinity = None


def _worker_init(factory, calibration, affinity_queue=None):
    global _worker_model, _worker_factory_error
    global _worker_calibration, _worker_calibrated, _worker_initial_values
    global _worker_cpu_affinity
    _worker_model = None
    _worker_factory_error = None
    _worker_calibration = calibration
    _worker_calibrated = False
    _worker_initial_values = None
    _worker_cpu_affinity = None
    if affinity_queue is not None:
        cpus = tuple(int(cpu) for cpu in affinity_queue.get())
        try:
            os.sched_setaffinity(0, cpus)
        except AttributeError as exc:
            raise RuntimeError("worker_cpu_count requires sched_setaffinity") from exc
        _worker_cpu_affinity = cpus
    try:
        _worker_model = factory()
    except Exception as exc:  # noqa: BLE001 - re-raised lazily, see below
        _worker_factory_error = exc


def _require_worker_model():
    # ProcessPoolExecutor's own initializer-failure handling has historically
    # been inconsistent across Python versions; capturing the exception in
    # _worker_init and re-raising it here, from an ordinary task, gives a
    # plain exception through future.result() like any other worker error.
    if _worker_factory_error is not None:
        raise RuntimeError(
            "ProcessPoolProblem worker failed to build its Model"
        ) from _worker_factory_error
    if _worker_model is None:
        raise RuntimeError("ProcessPoolProblem worker was not initialized")
    return _worker_model


def _worker_log_prob_batch(rows):
    _calibrate_worker()
    values = _require_worker_model().log_prob_batch(rows)
    global _worker_initial_values
    if _worker_initial_values is not None:
        # The calibration sequence is the semantic first batch for a sticky
        # router.  Its first row is evaluated by lcbinint during the pilot;
        # preserve those values rather than evaluating the same row again
        # after the router has frozen its VBM mask.
        values = [
            _worker_initial_values.get(tuple(row), value)
            for row, value in zip(rows, values)
        ]
        _worker_initial_values = None
    return values


def _worker_log_prob(theta):
    _calibrate_worker()
    return _require_worker_model().log_prob(theta)


def _worker_describe():
    model = _require_worker_model()
    return {
        "n_params": model.n_params(),
        "optimizer_bounds": [tuple(map(float, pair)) for pair in model.optimizer_bounds],
        "param_names": list(getattr(model, "param_names", [])),
        "transforms": list(getattr(model, "transforms", [])),
        "requires_process_calibration": bool(
            getattr(model, "_requires_process_calibration", lambda: False)()
        ),
        "cpu_affinity": _worker_cpu_affinity,
    }


def _worker_warmup(barrier):
    description = _worker_describe()
    barrier.wait(timeout=30)
    return description


def _calibrate_worker():
    """Run the shared, deterministic router pilot before first evaluation."""
    global _worker_calibrated, _worker_initial_values
    if _worker_calibrated or _worker_calibration is None:
        return
    rows = _worker_calibration.rows
    if rows is None:
        return
    model = _require_worker_model()
    # The first row can be outside a prior/guard.  Try the complete initial
    # batch in its original order so every worker either reaches the same
    # finite router pilot or has observed the same all-invalid sequence.
    initial_values = {}
    for row in rows:
        value = model.log_prob(row)
        initial_values[tuple(row)] = value
        if math.isfinite(value):
            break
    _worker_initial_values = initial_values
    _worker_calibrated = True


def _balanced_offsets(n, parts):
    base, extra = divmod(n, parts)
    offsets = [0]
    for index in range(parts):
        offsets.append(offsets[-1] + base + (1 if index < extra else 0))
    return offsets


class ProcessPoolProblem:
    """A ``Problem``/``Model``-compatible wrapper that evaluates
    ``log_prob_batch`` across a persistent pool of worker processes.

    Each worker builds its own independent model exactly once, by calling
    ``factory`` -- a picklable, argument-free callable, i.e. a module-level
    function or a ``functools.partial`` wrapping one. Lambdas and local
    closures are rejected eagerly at construction time, since Python's
    ``pickle`` serializes ordinary functions by import path, not by value,
    and a lambda/closure has no importable path for a worker process to
    resolve.

    The worker's model is never shared back to the parent process or across
    workers, so any native engine state it owns (an lcbinint ``LightCurve``,
    a VBM contour context, a compiled JAX function) lives entirely within
    that one process -- there is no cross-process shared mutable state to
    make safe.

    ``n_workers`` defaults to half the machine's logical CPU count (at
    least 1) rather than all of them, since this is typically run on a
    shared machine alongside other work; pass it explicitly to use more or
    fewer.
    """

    def __init__(
        self, factory, *, n_workers=None, mp_context="spawn",
        worker_cpu_count=None,
    ):
        if mp_context != "spawn":
            raise ValueError(
                "ProcessPoolProblem requires mp_context='spawn': native "
                "lcbinint/VBM/JAX state must not be inherited with fork"
            )
        try:
            pickle.dumps(factory)
        except (pickle.PicklingError, AttributeError, TypeError) as exc:
            raise TypeError(
                "factory must be a module-level function or a "
                "functools.partial wrapping one, not a lambda or local "
                f"closure: {exc}"
            ) from exc
        self._n_workers = (
            int(n_workers) if n_workers else max(1, (os.cpu_count() or 1) // 2)
        )
        if self._n_workers < 1:
            raise ValueError("n_workers must be at least 1")
        if worker_cpu_count is not None:
            worker_cpu_count = int(worker_cpu_count)
            if worker_cpu_count < 1:
                raise ValueError("worker_cpu_count must be at least 1")
        # The factory and construction parameters are the pool's entire
        # reconstruction recipe -- persisted so the instance can be pickled
        # (see __getstate__/__setstate__) and respawned in a fresh process,
        # e.g. when pocoMC checkpoints the sampler and later resumes it.
        self._factory = factory
        self._mp_context = mp_context
        self._worker_cpu_count = worker_cpu_count
        self._metadata = None
        self._calibration_rows_set = False
        self._warned_small_batch = False
        self._start()

    def _start(self):
        """Spawn the worker pool, manager and affinity queue from the stored
        construction recipe.  Called once at construction and again after
        unpickling; leaves ``_calibration.rows`` unset for the caller to
        restore."""
        context = multiprocessing.get_context(self._mp_context)
        if self._worker_cpu_count is not None:
            available = sorted(os.sched_getaffinity(0))
            required = self._n_workers * self._worker_cpu_count
            if required > len(available):
                raise ValueError(
                    "worker_cpu_count * n_workers exceeds available CPUs"
                )
            self._affinity_queue = context.Queue()
            for index in range(self._n_workers):
                start = index * self._worker_cpu_count
                self._affinity_queue.put(
                    tuple(available[start:start + self._worker_cpu_count])
                )
        else:
            self._affinity_queue = None
        self._manager = context.Manager()
        self._calibration = self._manager.Namespace()
        self._calibration.rows = None
        self._pool = ProcessPoolExecutor(
            max_workers=self._n_workers,
            mp_context=context,
            initializer=_worker_init,
            initargs=(self._factory, self._calibration, self._affinity_queue),
        )

    def __getstate__(self):
        """Pickle the pool as its construction recipe, not its live worker
        processes/manager/queue (which are not serializable).  The live
        object is left untouched, so an in-place checkpoint of the owning
        sampler does not disturb an ongoing run."""
        calibration_rows = None
        if self._calibration_rows_set and getattr(self, "_manager", None) is not None:
            calibration_rows = self._calibration.rows
        return {
            "factory": self._factory,
            "n_workers": self._n_workers,
            "mp_context": self._mp_context,
            "worker_cpu_count": self._worker_cpu_count,
            "calibration_rows": calibration_rows,
            "calibration_rows_set": self._calibration_rows_set,
        }

    def __setstate__(self, state):
        """Respawn a working pool from the recipe on resume, restoring any
        frozen router calibration so a resumed run pilots identically."""
        self._factory = state["factory"]
        self._n_workers = state["n_workers"]
        self._mp_context = state["mp_context"]
        self._worker_cpu_count = state["worker_cpu_count"]
        self._metadata = None
        self._calibration_rows_set = bool(state.get("calibration_rows_set"))
        self._warned_small_batch = False
        self._start()
        if self._calibration_rows_set:
            self._calibration.rows = state.get("calibration_rows")

    def _describe(self):
        if self._metadata is None:
            self._metadata = self._pool.submit(_worker_describe).result()
        return self._metadata

    def n_params(self):
        return self._describe()["n_params"]

    @property
    def optimizer_bounds(self):
        return self._describe()["optimizer_bounds"]

    @property
    def param_names(self):
        return self._describe()["param_names"]

    @property
    def transforms(self):
        return self._describe()["transforms"]

    def warmup(self):
        """Force every worker (not just one) through its factory/JIT path."""
        barrier = self._manager.Barrier(self._n_workers)
        futures = [self._pool.submit(_worker_warmup, barrier)
                   for _ in range(self._n_workers)]
        self._metadata = futures[0].result()
        for future in futures[1:]:
            future.result()
        return self

    @property
    def worker_cpu_count(self):
        """Requested CPUs per worker, or ``None`` when affinity is unmanaged."""
        queue = getattr(self, "_affinity_queue", None)
        return None if queue is None else 1

    def log_prob(self, theta):
        return self._pool.submit(_worker_log_prob, theta).result()

    def log_prob_batch(self, rows):
        rows = list(rows)
        n = len(rows)
        if n == 0:
            return []
        if (not self._calibration_rows_set and
                self._describe()["requires_process_calibration"]):
            self._calibration.rows = rows
            self._calibration_rows_set = True
        workers = min(self._n_workers, n)
        if n < self._n_workers and not self._warned_small_batch:
            warnings.warn(
                f"ProcessPoolProblem received a {n}-row batch with "
                f"{self._n_workers} workers; some workers will be idle and "
                "process/IPC overhead is likely to dominate for batches "
                "this small",
                stacklevel=2,
            )
            self._warned_small_batch = True
        offsets = _balanced_offsets(n, workers)
        chunks = [rows[offsets[i]:offsets[i + 1]] for i in range(workers)]
        futures = [self._pool.submit(_worker_log_prob_batch, chunk) for chunk in chunks]
        flat = []
        for future in futures:
            flat.extend(future.result())
        return flat

    def shutdown(self, *, wait=True):
        self._pool.shutdown(wait=wait)
        manager = getattr(self, "_manager", None)
        if manager is not None:
            manager.shutdown()
            self._manager = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.shutdown()

    def __del__(self):
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
        manager = getattr(self, "_manager", None)
        if manager is not None:
            manager.shutdown()


__all__ = ["ProcessPoolProblem"]
