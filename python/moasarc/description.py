"""Read-only views of the same dependencies that drive inference."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .obs import Site
from .priors import Prior


def _array_info(array):
    a = np.ascontiguousarray(array)
    return {"shape": list(a.shape), "dtype": a.dtype.str, "sha256": sha256(a.tobytes()).hexdigest()}


def _json(value):
    """Keep descriptions portable, without serializing user callables or raw catalogs."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, float, int, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, Site):
        return _json(vars(value))
    if isinstance(value, Prior):
        return {
            "distribution": type(value).__name__,
            **{k: _json(v) for k, v in vars(value).items() if not k.startswith("_")},
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "type": type(value).__name__,
            **{f.name: _json(getattr(value, f.name)) for f in fields(value) if f.init},
        }
    if hasattr(value, "__array__"):
        a = np.asarray(value)
        return _json(a.tolist()) if a.size <= 32 else _array_info(a)
    if callable(value):
        return {"callable": getattr(value, "__qualname__", type(value).__name__)}
    return {"type": type(value).__name__}


def describe(model):
    backend = model._backend
    plan = model._plan
    lens = model.system.lens
    data = backend.event
    frame = {"t_ref": lens.t_ref, "parallax": lens.parallax}
    datasets = {}
    if data:
        frame["sky_deg"] = [data.sky.ra_deg, data.sky.dec_deg] if data.sky else None
        frame["observer"] = lens.resolve_reference_observer(data) or "earth"
        for d in data:
            datasets[d.name] = dict(
                band=d.band,
                observatory=d.observatory,
                site=d.site,
                epochs=len(d),
                limb_darkening=d.limb_darkening,
                k=d.k,
                emin=d.emin,
                **{name: _array_info(getattr(d, name)) for name in ("time", "flux", "flux_err")},
            )
    photometry = None
    if model.photometry:
        photometry = {
            "flux": model.photometry.flux,
            "shared_source": plan.shared,
            "reference": backend._pending_light_curve.reference,
            "datasets": datasets,
        }
    term = backend._galactic_prior_term
    if term is not None:
        frame["galactic_velocity_auyr"] = term.reference_velocity
    priors = {p.name: p.prior for p in backend._parameters if plan.owners[p.name] == "prior"}
    if backend._parallax_amplitude_bounds is not None:
        priors["piE"] = model.priors["piE"]
    return _json(
        {
            "schema": 1,
            "event": data.name if data else None,
            "frame": frame,
            "lens": lens,
            "engine": backend.engine_name,
            "numerics": backend.numerics,
            "photometry": photometry,
            "galactic": term.metadata() if term else None,
            "theta_star": model.system.theta_star,
            "priors": priors,
            "fixed": backend._fixed,
            "derived": backend._quantities,
            "constraints": model.constraints,
            "observations": model.observations,
            "sampled": backend.param_names,
            "owners": plan.owners,
            "inputs": plan.inputs,
            "data_ids": plan.data_ids,
        }
    )


@dataclass(frozen=True)
class _Graph:
    source: str

    def _render(self, fmt):
        if fmt == "dot":
            return self.source.encode()
        if fmt not in ("svg", "png", "pdf"):
            raise ValueError("Use a .dot, .svg, .png or .pdf filename")
        try:
            return subprocess.run(
                ["dot", "-T" + fmt], input=self.source.encode(), capture_output=True, check=True
            ).stdout
        except FileNotFoundError as error:
            raise RuntimeError("Install Graphviz to render images or save a .dot file") from error

    def _repr_svg_(self):
        return self._render("svg").decode()


def render_model(model, filename=None):
    """Draw the parameter dependencies, including unresolved inputs, in a notebook or file."""
    plan = model._plan
    lines = ["digraph model {", "  rankdir=LR", '  node [fontname="Helvetica", fontsize=11]']
    quote = json.dumps

    def node(key, label, shape):
        lines.append(f"  {quote(key)} [shape={shape}, label={quote(label, ensure_ascii=False)}]")

    def dependencies(key, inputs):
        for name in inputs:
            lines.append(f"  {quote('p:' + name)} -> {quote(key)}")

    types = {p.name: type(p.prior).__name__ for p in plan.backend._parameters}
    for name, owner in plan.owners.items():
        if owner == "fixed":
            label = f"{name} = {plan.backend._fixed[name]:g}"
        elif owner == "prior":
            label = f"{name} ~ {types[name]}"
        else:
            label = f"{name} ({owner})"
        node("p:" + name, label, "ellipse" if owner != "derived" else "box")
    for name in plan.check.missing:
        node("p:" + name, name + " (missing)", "octagon")
    for quantity in model.system.derived:
        dependencies("p:" + quantity.name, quantity.inputs)
    for name, inputs in plan.inputs.items():
        label = name
        if name == "photometry":
            label += " (" + model.photometry.flux + ")"
        if name == "galactic":
            label += " (" + model.galactic.mode + ")"
        if plan.data_ids.get(name):
            label += "\n" + ", ".join(plan.data_ids[name])
        shape = "diamond" if any(c.name == name for c in model.constraints) else "box"
        node("term:" + name, label, shape)
        dependencies("term:" + name, inputs)
    graph = _Graph("\n".join(lines + ["}"]))
    if filename is not None:
        path = Path(filename)
        path.write_bytes(graph._render(path.suffix[1:].lower()))
    return graph
