"""Process-level orchestration for independent HMC chain campaigns.

The HMC kernel remains owned by :mod:`moasarc.hmc`.  This module owns the
outer process boundary used when a callback-backed target should run in
independent OS processes rather than NumPyro's multi-device chain method.
Each worker writes a resumable ``.npz`` shard and a live progress log.  The
merged output is created only after every worker shard has been validated.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
import zipfile

import numpy as np


CommandFactory = Callable[["ChainWorker"], Sequence[str | os.PathLike[str]]]


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ChainWorker:
    """Paths and deterministic identity assigned to one worker process."""

    index: int
    seed: int
    output: Path
    progress_log: Path
    console_log: Path


@dataclass(frozen=True)
class IndependentChainConfig:
    """Configuration for an independent-process chain campaign.

    ``num_samples`` is used to validate and concatenate worker shards.  The
    model-specific worker command may receive warmup and other settings; put
    those in ``metadata`` so they are captured in the campaign manifest.
    """

    output_dir: Path
    working_directory: Path | None = None
    workers: int = 4
    seed: int = 0
    num_samples: int = 1
    resume: bool = False
    resource_interval: float = 5.0
    launcher_log_path: Path | None = None
    resource_log_path: Path | None = None
    thread_environment: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)
    jobs: int | None = None

    def __post_init__(self) -> None:
        output_dir = Path(self.output_dir).expanduser().resolve()
        object.__setattr__(self, "output_dir", output_dir)
        if self.working_directory is not None:
            object.__setattr__(
                self,
                "working_directory",
                Path(self.working_directory).expanduser().resolve(),
            )
        for name in ("workers", "num_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.jobs is not None and (
            isinstance(self.jobs, bool) or int(self.jobs) != self.jobs or self.jobs < 1
        ):
            raise ValueError("jobs must be a positive integer")
        if not np.isfinite(self.resource_interval) or self.resource_interval <= 0.0:
            raise ValueError("resource_interval must be positive and finite")
        if self.launcher_log_path is not None:
            object.__setattr__(
                self,
                "launcher_log_path",
                Path(self.launcher_log_path).expanduser().resolve(),
            )
        if self.resource_log_path is not None:
            object.__setattr__(
                self,
                "resource_log_path",
                Path(self.resource_log_path).expanduser().resolve(),
            )
        object.__setattr__(self, "thread_environment", dict(self.thread_environment))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class IndependentChainResult:
    """Validated artifacts returned by :class:`IndependentChainRunner`."""

    output: Path
    manifest: Path
    status: Path
    resource_log: Path
    workers: tuple[ChainWorker, ...]
    merged_samples: Mapping[str, np.ndarray]


def _valid_shard(path: Path, *, samples: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with np.load(path, allow_pickle=False) as loaded:
            if not loaded.files:
                return False
            shapes = [np.asarray(loaded[name]).shape for name in loaded.files]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False
    return all(
        len(shape) >= 2 and shape[0] == 1 and shape[1] == samples
        for shape in shapes
    )


def _default_thread_environment() -> dict[str, str]:
    # The process count is the intended parallelism boundary for native
    # photometry.  Prevent each worker from multiplying BLAS/OpenMP pools.
    return {
        name: "1"
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }


def _merge_shards(
    workers: Sequence[ChainWorker],
    output: Path,
    *,
    samples: int,
) -> dict[str, np.ndarray]:
    arrays: dict[str, list[np.ndarray]] = {}
    names: tuple[str, ...] | None = None
    for worker in workers:
        with np.load(worker.output, allow_pickle=False) as loaded:
            current_names = tuple(sorted(loaded.files))
            if names is None:
                names = current_names
            if current_names != names:
                raise RuntimeError(
                    "worker shards expose different sample names: "
                    f"{worker.output} has {current_names}, expected {names}"
                )
            for name in names:
                values = np.asarray(loaded[name])
                if values.ndim < 2 or values.shape[0] != 1 or values.shape[1] != samples:
                    raise RuntimeError(
                        f"worker shard {worker.output} has invalid shape for "
                        f"{name}: {values.shape}"
                    )
                arrays.setdefault(name, []).append(values)
    merged = {name: np.concatenate(values, axis=0) for name, values in arrays.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp.npz")
    np.savez_compressed(temporary, **merged)
    temporary.replace(output)
    return merged


def _resource_snapshot(processes: Mapping[int, subprocess.Popen]) -> str:
    running = {
        index: process
        for index, process in processes.items()
        if process.poll() is None
    }
    if not running:
        return f"timestamp={_utc_now()} workers=none"
    pid_list = ",".join(str(process.pid) for process in running.values())
    try:
        completed = subprocess.run(
            ["ps", "-o", "pid=,rss=,%cpu=,stat=", "-p", pid_list],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        return f"timestamp={_utc_now()} ps_error={error!r}"
    rows = []
    total_rss = 0
    for line in completed.stdout.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            pid = int(fields[0])
            rss = int(fields[1])
        except ValueError:
            continue
        total_rss += rss
        rows.append(
            f"pid={pid} rss_kb={rss} cpu_percent={fields[2]} stat={fields[3]}"
        )
    return (
        f"timestamp={_utc_now()} total_rss_kb={total_rss} "
        + " ".join(rows)
    )


class IndependentChainRunner:
    """Run one caller-supplied HMC command per independent worker.

    The command factory receives a :class:`ChainWorker` containing its seed
    and artifact paths.  The command must write ``worker.output`` as an NPZ
    with arrays shaped ``(1, num_samples, ...)``.  This deliberately keeps
    model construction caller-owned while making process orchestration,
    logging, resource accounting, resume, and merge reusable.
    """

    def __init__(self, config: IndependentChainConfig, command_factory: CommandFactory, *, on_output=None):
        if not isinstance(config, IndependentChainConfig):
            raise TypeError("config must be an IndependentChainConfig")
        if not callable(command_factory):
            raise TypeError("command_factory must be callable")
        self.config = config
        self.command_factory = command_factory
        self.on_output = on_output

    def _workers(self) -> tuple[ChainWorker, ...]:
        output_dir = self.config.output_dir
        return tuple(
            ChainWorker(
                index=index,
                seed=int(self.config.seed) + index,
                output=output_dir / f"worker_{index:02d}.npz",
                progress_log=output_dir / f"worker_{index:02d}.progress.log",
                console_log=output_dir / f"worker_{index:02d}.console.log",
            )
            for index in range(self.config.workers)
        )

    @staticmethod
    def _command(factory: CommandFactory, worker: ChainWorker) -> list[str]:
        command = factory(worker)
        if isinstance(command, (str, bytes)):
            raise TypeError("command_factory must return a sequence, not a string")
        values = [os.fspath(value) for value in command]
        if not values:
            raise ValueError("command_factory returned an empty command")
        return values

    def run(self) -> IndependentChainResult:
        config = self.config
        config.output_dir.mkdir(parents=True, exist_ok=True)
        workers = self._workers()
        commands = {
            worker.index: self._command(self.command_factory, worker)
            for worker in workers
        }
        final_output = config.output_dir / "samples.npz"
        manifest_path = config.output_dir / "manifest.json"
        status_path = config.output_dir / "status.json"
        resource_log_path = config.resource_log_path or config.output_dir / "resource.log"
        launcher_log_path = config.launcher_log_path or config.output_dir / "launcher.log"
        manifest = {
            "runner": "moasarc.IndependentChainRunner",
            "output": str(final_output),
            "output_dir": str(config.output_dir),
            "working_directory": str(config.working_directory or config.output_dir),
            "workers": config.workers,
            "jobs": config.jobs or config.workers,
            "seed": config.seed,
            "seeds": [worker.seed for worker in workers],
            "num_samples": config.num_samples,
            "commands": {str(index): command for index, command in commands.items()},
            "progress_logs": [str(worker.progress_log) for worker in workers],
            "console_logs": [str(worker.console_log) for worker in workers],
            "resource_log": str(resource_log_path),
            "created_utc": _utc_now(),
            "thread_environment": {
                **_default_thread_environment(),
                **dict(config.thread_environment),
            },
            "metadata": dict(config.metadata),
        }
        _write_json(manifest_path, manifest)

        pending = []
        states: dict[str, str] = {}
        for worker in workers:
            if config.resume and _valid_shard(worker.output, samples=config.num_samples):
                states[str(worker.index)] = "resumed"
            else:
                states[str(worker.index)] = "pending"
                pending.append(worker)
        _write_json(
            status_path,
            {"state": "running", "workers": states, "updated_utc": _utc_now()},
        )

        environment = os.environ.copy()
        environment.update(
            {
                **_default_thread_environment(),
                **dict(config.thread_environment),
            }
        )
        processes: dict[int, subprocess.Popen] = {}
        console_handles: dict[int, object] = {}
        selector = selectors.DefaultSelector()
        launcher_log_path.parent.mkdir(parents=True, exist_ok=True)
        resource_log_path.parent.mkdir(parents=True, exist_ok=True)
        next_resource = 0.0
        queue = deque(pending)
        active = set()
        partial_lines = {}
        try:
            with launcher_log_path.open("a", encoding="utf-8", buffering=1) as launcher_log, resource_log_path.open(
                "a", encoding="utf-8", buffering=1
            ) as resource_log:
                launcher_log.write(
                    f"[moasarc] campaign start workers={config.workers} "
                    f"pending={len(pending)} output={final_output}\n"
                )
                resource_log.write(
                    f"timestamp={_utc_now()} campaign_start workers={config.workers}\n"
                )
                def launch(worker):
                    worker.console_log.parent.mkdir(parents=True, exist_ok=True)
                    handle = worker.console_log.open("a", encoding="utf-8", buffering=1)
                    handle.write("$ " + " ".join(commands[worker.index]) + "\n")
                    handle.flush()
                    process = subprocess.Popen(
                        commands[worker.index],
                        cwd=str(config.working_directory or config.output_dir),
                        env=environment,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        text=False,
                        bufsize=0,
                        start_new_session=True,
                    )
                    processes[worker.index] = process
                    active.add(worker.index)
                    console_handles[worker.index] = handle
                    selector.register(process.stdout, selectors.EVENT_READ, worker.index)
                    launcher_log.write(
                        f"[moasarc] worker={worker.index} pid={process.pid} "
                        f"seed={worker.seed}\n"
                    )

                def report(index, text, *, final=False):
                    lines = (partial_lines.pop(index, "") + text).split("\n")
                    if not final:
                        partial_lines[index] = lines.pop()
                    for line in lines:
                        if not line:
                            continue
                        launcher_log.write(f"[worker {index}] {line}\n")
                        if self.on_output is None:
                            print(f"[worker {index}] {line}", flush=True)
                        else:
                            self.on_output(index, line)

                slots = min(int(config.jobs or config.workers), config.workers)
                while queue or active:
                    while queue and len(active) < slots:
                        launch(queue.popleft())
                    for key, _events in selector.select(timeout=0.5):
                        index = key.data
                        chunk = os.read(key.fileobj.fileno(), 4096)
                        if chunk:
                            value = chunk.decode("utf-8", errors="replace")
                            console_handles[index].write(value)
                            console_handles[index].flush()
                            report(index, value)
                        else:
                            report(index, "", final=True)
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                    for index in tuple(active):
                        process = processes[index]
                        if not process.stdout.closed or process.poll() is None:
                            continue
                        active.remove(index)
                        states[str(index)] = "done" if process.returncode == 0 else f"failed:{process.returncode}"
                    now = time.monotonic()
                    if now >= next_resource:
                        resource_log.write(_resource_snapshot(processes) + "\n")
                        resource_log.flush()
                        next_resource = now + config.resource_interval
                resource_log.write(_resource_snapshot(processes) + "\n")
                launcher_log.write(
                    "[moasarc] worker states=" + json.dumps(states, sort_keys=True) + "\n"
                )
        except KeyboardInterrupt:
            for index, process in processes.items():
                if process.poll() is None:
                    states[str(index)] = "interrupted"
            self._terminate(processes)
            _write_json(
                status_path,
                {
                    "state": "interrupted",
                    "workers": states,
                    "updated_utc": _utc_now(),
                },
            )
            raise
        except BaseException:
            self._terminate(processes)
            raise
        finally:
            selector.close()
            for handle in console_handles.values():
                handle.close()

        if any(state not in {"done", "resumed"} for state in states.values()):
            _write_json(
                status_path,
                {"state": "failed", "workers": states, "updated_utc": _utc_now()},
            )
            raise RuntimeError("one or more independent chain workers failed")

        merged = _merge_shards(workers, final_output, samples=config.num_samples)
        _write_json(
            status_path,
            {
                "state": "complete",
                "workers": states,
                "merged_samples": {
                    name: list(values.shape) for name, values in merged.items()
                },
                "updated_utc": _utc_now(),
            },
        )
        return IndependentChainResult(
            output=final_output,
            manifest=manifest_path,
            status=status_path,
            resource_log=resource_log_path,
            workers=workers,
            merged_samples=merged,
        )

    @staticmethod
    def _terminate(processes: Mapping[int, subprocess.Popen]) -> None:
        for process in processes.values():
            if process.poll() is not None:
                continue
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
        for process in processes.values():
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


__all__ = [
    "ChainWorker",
    "IndependentChainConfig",
    "IndependentChainResult",
    "IndependentChainRunner",
]
