"""Optional, append-only analysis directories. All inference lives in Model."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from weakref import ref

import numpy as np

from .description import _json
from .hmc import NUTSConfig, _atomic_savez
from .inference import OptimizationResult, OptimizeConfig, SVIConfig
from .smc import SMCConfig


def _write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(_json(data), indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _settings(method, options):
    """Record defaults as well as overrides, without traversing a compiled target."""
    if method == "fisher":
        config = {"num_draws": options.get("num_draws", 1000), "seed": options.get("seed", 0)}
    else:
        cls = {"nuts": NUTSConfig, "optimize": OptimizeConfig, "svi": SVIConfig, "smc": SMCConfig}[
            method
        ]
        config = options.get("config") or cls(
            **{f.name: options[f.name] for f in fields(cls) if f.name in options and f.init}
        )
    result = {"config": config}
    for key in (
        "initial_values",
        "init_param",
        "parameterization",
        "nuts_config",
        "initializer_options",
        "initial_position",
        "initial_covariance",
        "jit",
    ):
        if options.get(key) is not None:
            result[key] = options[key]
    if options.get("init") is not None:
        obj = options["init"]
        result["init"] = obj if isinstance(obj, str) else type(obj).__name__
    if options.get("starts") is not None:
        starts = options["starts"]
        if isinstance(starts, (Mapping, OptimizationResult)):
            starts = (starts,)
        result["starts"] = [getattr(p, "init_param", p) for p in starts]
    if options.get("branch_results") is not None:
        result["reuse_branches"] = True
    if options.get("target") is not None:
        result["target"] = options["target"].metadata()
    return result


def _save_result(path, result):
    if isinstance(result, OptimizationResult):
        _write(path / "point.json", result.init_param)
        return {
            "success": result.success,
            "iterations": result.iterations,
            "message": result.message,
            "log_density": result.log_density,
            "chart": result.target.parameterization_metadata(),
        }
    _atomic_savez(path / "samples.npz", result.samples)
    fields = ("sampler_positions", "log_density", "weights", "component_labels", "mean", "covariance")
    arrays = {k: getattr(result, k) for k in fields if hasattr(result, k)}
    arrays.update({f"field_{k}": v for k, v in getattr(result, "extra_fields", {}).items()})
    adaptation = getattr(result, "adaptation", {})
    for key in ("step_size", "inverse_mass_matrix"):
        if key in adaptation:
            arrays[key] = adaptation[key]
    _atomic_savez(path / "sampler.npz", arrays)
    diagnostics = dict(result.diagnostics)
    if hasattr(result, "target"):
        diagnostics["chart"] = result.target.parameterization_metadata()
    if hasattr(result, "divergences"):
        diagnostics.update(divergences=result.divergences, chart=result.parameterization)
    if hasattr(result, "stages"):
        diagnostics.update(stages=result.stages, log_evidence=result.log_evidence, pilots=result.pilots)
        if result.recycled is not None:
            _atomic_savez(path / "recycled.npz", result.recycled.samples)
            _atomic_savez(
                path / "recycled_sampler.npz",
                {
                    k: getattr(result.recycled, k)
                    for k in (*fields, "source_beta")
                    if hasattr(result.recycled, k)
                },
            )
    return diagnostics


class _Start(dict):
    """Physical initial values with their provenance, still accepted as a mapping."""

    def __init__(self, values, path, index):
        super().__init__(values)
        self.path = path
        self.index = index


@dataclass(frozen=True)
class Run:
    """Read one saved calculation. A completed run can still have poor diagnostics."""

    path: Path

    @property
    def info(self):
        return _read(self.path / "run.json")

    @property
    def model(self):
        return _read(self.path / "model.json")

    @property
    def settings(self):
        return _read(self.path / "settings.json")

    @property
    def diagnostics(self):
        self._require_complete()
        return _read(self.path / "diagnostics.json")

    def _require_complete(self):
        if self.info["status"] != "complete":
            raise ValueError(f"Run {self.path.name} is not complete")

    def posterior(self, *, recycled=False):
        """Read physical samples and their matching weights (None for unweighted draws)."""
        self._require_complete()
        names = ("recycled", "recycled_sampler") if recycled else ("samples", "sampler")
        if not (self.path / f"{names[0]}.npz").is_file():
            raise ValueError("No such posterior in this run")
        with (
            np.load(self.path / f"{names[0]}.npz", allow_pickle=False) as samples,
            np.load(self.path / f"{names[1]}.npz", allow_pickle=False) as sampler,
        ):
            return dict(samples), sampler.get("weights")

    def start(self, model, *, index=None):
        """Transfer a fitted point or one explicit flattened draw in shared physical coordinates."""
        self._require_complete()
        old, new = self.model, model.describe()
        old_sky, new_sky = (d["frame"].get("sky_deg") for d in (old, new))
        if old["event"] != new["event"] or (old_sky and new_sky and old_sky != new_sky):
            raise ValueError("Different event or sky position")
        frame_keys = ("t_ref", "observer")
        if (
            old["frame"]["parallax"]
            and new["frame"]["parallax"]
            and any(old["frame"].get(k) != new["frame"].get(k) for k in frame_keys)
        ):
            raise ValueError("Different parallax frame. Rebase the physical parameters explicitly")
        if old["frame"]["t_ref"] != new["frame"]["t_ref"] and any(
            old["lens"][key] != off and new["lens"][key] != off
            for key, off in (("orbital_motion", "static"), ("xallarap", "none"))
        ):
            raise ValueError("Different orbital reference epochs. Rebase the orbit explicitly")
        if self.info["method"] == "optimize":
            if index is not None:
                raise ValueError("An optimization has only one point")
            point = _read(self.path / "point.json")
        else:
            if index is None:
                raise ValueError("Select an explicit draw with index=")
            point = {k: float(a.reshape(-1)[index]) for k, a in self.posterior()[0].items()}
        shared = {k: point[k] for k in new["sampled"] if k in old["sampled"] and k in point}
        if not shared:
            raise ValueError("No common sampled parameters")
        return _Start(shared, self.path, index)


class Project:
    """Allocate a new directory per invocation. Existing runs are never overwritten."""

    def __init__(self, directory):
        self.path = Path(directory).expanduser().resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self._results = {}

    def _ids(self):
        return sorted(
            int(p.name)
            for p in self.path.iterdir()
            if p.is_dir() and p.name.isdigit() and p.name == f"{int(p.name):03d}"
        )

    def __getitem__(self, key):
        path = self.path / f"{int(key):03d}"
        if not (path / "run.json").is_file():
            raise KeyError(key)
        return Run(path)

    def _saved_path(self, result):
        entry = self._results.get(id(result))
        if entry is not None and entry[0]() is result:
            return entry[1]

    def run_for(self, result):
        """Find the run saved by this Project instance, even after later fits."""
        path = self._saved_path(result)
        if path is None:
            raise ValueError("Result was not saved by this Project instance. Use project[run_id] to reopen a run.")
        return Run(path)

    def history(self):
        """Return a chronological list of runs, including recorded failures."""
        return [self[i].info for i in self._ids() if (self.path / f"{i:03d}" / "run.json").is_file()]

    def summary(self):
        rows = ["run  method    status     seconds  event  inputs"]
        for row in self.history():
            seconds = f"{row['seconds']:.2f}" if "seconds" in row else "-"
            inputs = ", ".join(p["run"] for p in row.get("inputs", ()))
            rows.append(
                f"{row['id']:03d}  {row['method']:<9} {row['status']:<10} "
                f"{seconds:>7}  {row['event'] or '-'}  {inputs}".rstrip()
            )
        return "\n".join(rows)

    def compare(self, left, right):
        """Compare the recorded model declarations independently of sampler settings."""
        a, b = self[left].model, self[right].model
        return {k: (a.get(k), b.get(k)) for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}

    def _inputs(self, options):
        inputs = []
        for key in ("init", "init_param", "initial_values", "starts", "branch_results"):
            value = options.get(key)
            for item in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(item, _Start):
                    path = item.path
                    inputs.append(
                        {
                            "run": path.name if path.parent == self.path else str(path),
                            "index": item.index,
                        }
                    )
                elif (path := self._saved_path(item)) is not None:
                    inputs.append({"run": path.name})
        return inputs

    def _run(self, model, method, runner, options):
        declaration = model.describe()
        options = dict(options)
        if options.get("starts") is not None and not isinstance(
            options["starts"], (Mapping, OptimizationResult)
        ):
            options["starts"] = tuple(options["starts"])
        if method in ("nuts", "smc"):
            config = options.get("config")
            if options.get("output_dir", getattr(config, "output_dir", None)) not in ("auto", None):
                raise ValueError("Project controls output_dir when save is set")
        number = max(self._ids(), default=0) + 1
        while True:
            path = self.path / f"{number:03d}"
            try:
                path.mkdir()
                break
            except FileExistsError:
                number += 1
        record = {
            "schema": 1,
            "id": number,
            "event": declaration["event"],
            "method": method,
            "inputs": self._inputs(options),
            "status": "running",
            "started": datetime.now(timezone.utc).isoformat(),
        }
        _write(path / "model.json", declaration)
        _write(path / "run.json", record)
        start = perf_counter()
        try:
            if method in ("nuts", "smc"):
                if config is None:
                    options["output_dir"] = path / "chains"
                else:
                    options["config"] = replace(config, output_dir=path / "chains")
            _write(path / "settings.json", _settings(method, options))
            result = runner(**options)
            diagnostics = _save_result(path, result)
            _write(path / "diagnostics.json", diagnostics)
            self._results[id(result)] = (ref(result), path)
            record["status"] = "complete"
            return result
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            record["seconds"] = perf_counter() - start
            _write(path / "run.json", record)
