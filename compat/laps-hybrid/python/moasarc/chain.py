"""HDF5 persistence and batched physical-chain materialization."""

from __future__ import annotations

import json
import os
from pathlib import Path
import uuid

import numpy as np

from ._moasarc import sample


def materialize_physical(chain, model, *, rng=None, chunk_size=256):
    """Return a chain carrying conditional physical draws.

    Posterior and gapmoe physical evaluations are issued in compiled chunks;
    this function never evaluates one chain row at a time.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    generator = np.random.default_rng() if rng is None else rng
    positions = np.asarray(chain.get_samples(flat=True), dtype=float)
    fields = {}
    for begin in range(0, len(positions), chunk_size):
        rows = model.sample_physical_batch(
            positions[begin : begin + chunk_size], rng=generator
        )
        for name in rows[0] if rows else ():
            fields.setdefault(name, []).extend(float(row[name]) for row in rows)
    physical = {
        name: np.asarray(values, dtype=float).reshape(chain.nsteps, chain.nwalkers)
        for name, values in fields.items()
    }
    return sample._chain_from_arrays(
        chain.get_samples(flat=False),
        chain.get_log_prob(flat=False),
        list(chain.param_names),
        list(chain.transforms),
        float(chain.acceptance_fraction),
        physical,
    )


def save_chain(chain, path, *, metadata=None, overwrite=False):
    """Atomically save a chain and all physical auxiliaries to HDF5."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("save_chain requires the moasarc[io] extra") from exc
    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.tmp-{uuid.uuid4().hex}"
    )
    try:
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset(
                "chain", data=chain.get_samples(flat=False), compression="gzip", shuffle=True
            )
            handle.create_dataset(
                "log_prob", data=chain.get_log_prob(flat=False), compression="gzip", shuffle=True
            )
            physical = chain.get_physical(flat=False)
            if physical:
                group = handle.create_group("physical")
                for name, values in physical.items():
                    group.create_dataset(name, data=values, compression="gzip", shuffle=True)
            handle.attrs["format"] = "moasarc-chain-v1"
            handle.attrs["param_names"] = list(chain.param_names)
            handle.attrs["transforms"] = list(chain.transforms)
            handle.attrs["acceptance_fraction"] = float(chain.acceptance_fraction)
            handle.attrs["metadata_json"] = json.dumps(metadata or {}, sort_keys=True)
            handle.flush()
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_chain(path, *, return_metadata=False):
    """Load an HDF5 chain created by :func:`save_chain`."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("load_chain requires the moasarc[io] extra") from exc
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("format", "") != "moasarc-chain-v1":
            raise ValueError("unsupported moasarc chain format")
        physical = {
            name: np.asarray(values)
            for name, values in handle.get("physical", {}).items()
        }
        chain = sample._chain_from_arrays(
            np.asarray(handle["chain"]),
            np.asarray(handle["log_prob"]),
            [str(value) for value in handle.attrs.get("param_names", ())],
            [str(value) for value in handle.attrs.get("transforms", ())],
            float(handle.attrs.get("acceptance_fraction", 0.0)),
            physical,
        )
        metadata = json.loads(handle.attrs.get("metadata_json", "{}"))
    return (chain, metadata) if return_metadata else chain


class HDF5Backend:
    """Append-only, chunked HDF5 writer for long-running samplers."""

    def __init__(self, path, *, overwrite=False, chunk_steps=64):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("HDF5Backend requires the moasarc[io] extra") from exc
        mode = "w" if overwrite else "x"
        self._handle = h5py.File(path, mode)
        self.chunk_steps = int(chunk_steps)
        if self.chunk_steps < 1:
            raise ValueError("chunk_steps must be positive")
        self._initialized = False

    def initialize(self, nwalkers, ndim, *, param_names=(), transforms=()):
        if self._initialized:
            raise RuntimeError("HDF5Backend is already initialized")
        chunks = (self.chunk_steps, int(nwalkers), int(ndim))
        self._handle.create_dataset(
            "chain", shape=(0, nwalkers, ndim), maxshape=(None, nwalkers, ndim),
            dtype="f8", chunks=chunks,
        )
        self._handle.create_dataset(
            "log_prob", shape=(0, nwalkers), maxshape=(None, nwalkers),
            dtype="f8", chunks=(self.chunk_steps, int(nwalkers)),
        )
        self._handle.attrs["format"] = "moasarc-chain-v1"
        self._handle.attrs["param_names"] = list(param_names)
        self._handle.attrs["transforms"] = list(transforms)
        self._handle.attrs["acceptance_fraction"] = 0.0
        self._handle.attrs["metadata_json"] = "{}"
        self._initialized = True

    def append(self, positions, log_prob):
        positions = np.asarray(positions, dtype=float)
        log_prob = np.asarray(log_prob, dtype=float)
        if positions.ndim == 2:
            positions = positions[None, ...]
        if log_prob.ndim == 1:
            log_prob = log_prob[None, ...]
        if not self._initialized:
            self.initialize(positions.shape[1], positions.shape[2])
        if positions.shape[:2] != log_prob.shape:
            raise ValueError("positions and log_prob shapes do not match")
        begin = self._handle["chain"].shape[0]
        end = begin + positions.shape[0]
        self._handle["chain"].resize(end, axis=0)
        self._handle["log_prob"].resize(end, axis=0)
        self._handle["chain"][begin:end] = positions
        self._handle["log_prob"][begin:end] = log_prob
        self._handle.flush()

    def finalize(self, acceptance_fraction):
        if not self._initialized:
            raise RuntimeError("HDF5Backend is not initialized")
        self._handle.attrs["acceptance_fraction"] = float(acceptance_fraction)
        self._handle.flush()

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


__all__ = [
    "HDF5Backend",
    "load_chain",
    "materialize_physical",
    "save_chain",
]
