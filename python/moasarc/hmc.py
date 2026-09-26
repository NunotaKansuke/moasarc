"""NumPyro NUTS execution for compiled moasarc targets."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field, replace
from collections.abc import Mapping
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .parameterization import (
    ParameterizationConfig,
    fit_conditional_parallax,
    galactic_tangent_basis,
    parallax_is_ring_like,
)
from .target import CompiledTarget


@dataclass(frozen=True)
class NUTSConfig:
    num_warmup: int = 1000
    num_samples: int = 1000
    num_chains: int = 4
    seed: int = 0
    target_accept: float = 0.9
    max_tree_depth: int = 10
    dense_mass: bool = True
    x64: bool = True
    chain_method: str = "sequential"
    potential_evaluation: str = "callback"
    progress_log_path: str | Path | None = None
    progress_bar: bool = True
    parameterization: ParameterizationConfig = field(
        default_factory=ParameterizationConfig
    )
    pilot_warmup: int = 250
    pilot_samples: int = 250
    max_retries: int = 1
    divergence_threshold: float = 0.01
    retry_target_accept_step: float = 0.05
    init_param: Mapping[str, float] | None = None

    def __post_init__(self):
        for name in ("num_warmup", "num_samples", "num_chains"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("pilot_warmup", "pilot_samples", "max_retries"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("seed", "max_tree_depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} must be an integer")
        if not 0.5 < self.target_accept < 1.0:
            raise ValueError("target_accept must be between 0.5 and 1")
        if not 1 <= self.max_tree_depth <= 15:
            raise ValueError("max_tree_depth must be between 1 and 15")
        if self.chain_method not in {"sequential", "parallel", "vectorized"}:
            raise ValueError("invalid NumPyro chain_method")
        if self.potential_evaluation not in {"callback", "inline"}:
            raise ValueError(
                "potential_evaluation must be 'callback' or 'inline'"
            )
        if self.progress_log_path is not None:
            try:
                progress_log_path = Path(self.progress_log_path).expanduser()
            except TypeError as error:
                raise TypeError("progress_log_path must be path-like") from error
            object.__setattr__(self, "progress_log_path", progress_log_path)
        if not 0.0 <= self.divergence_threshold < 1.0:
            raise ValueError("divergence_threshold must be in [0, 1)")
        if not 0.0 < self.retry_target_accept_step < 0.5:
            raise ValueError("retry_target_accept_step must be in (0, 0.5)")
        if not isinstance(self.parameterization, ParameterizationConfig):
            raise TypeError("parameterization must be ParameterizationConfig")
        if self.init_param is None:
            normalized = {}
        elif not isinstance(self.init_param, Mapping):
            raise TypeError("init_param must be a mapping of physical values")
        else:
            normalized = {}
            for raw_name, raw_value in self.init_param.items():
                name = str(raw_name)
                if not name:
                    raise ValueError("init_param names must be non-empty")
                try:
                    value = float(raw_value)
                except (TypeError, ValueError) as error:
                    raise TypeError(
                        f"init_param value for {name!r} must be a scalar number"
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(
                        f"init_param value for {name!r} must be finite"
                    )
                normalized[name] = value
        object.__setattr__(self, "init_param", normalized)


@dataclass
class HMCAttempt:
    role: str
    target: CompiledTarget
    sampler_positions: np.ndarray
    samples: dict[str, np.ndarray]
    extra_fields: dict[str, np.ndarray]
    target_accept: float
    diagnostics: dict[str, Any]
    mcmc: Any = field(repr=False)

    @property
    def divergences(self):
        values = self.extra_fields.get("diverging")
        return int(np.count_nonzero(values)) if values is not None else 0

    @property
    def divergence_fraction(self):
        values = self.extra_fields.get("diverging")
        return float(np.mean(values)) if values is not None and np.size(values) else 0.0


@dataclass
class HMCResult:
    samples: dict[str, np.ndarray]
    sampler_positions: np.ndarray
    extra_fields: dict[str, np.ndarray]
    diagnostics: dict[str, Any]
    parameterization: dict[str, Any]
    attempts: list[HMCAttempt]
    mcmc: Any = field(repr=False)

    @property
    def divergences(self):
        values = self.extra_fields.get("diverging")
        return int(np.count_nonzero(values)) if values is not None else 0

    def get_samples(self, *, group_by_chain=True):
        if group_by_chain:
            return self.samples
        return {
            name: values.reshape((-1,) + values.shape[2:])
            for name, values in self.samples.items()
        }


class _TeeStream:
    """Write a progress stream to the terminal and a line-flushed log."""

    def __init__(self, stream, log):
        self._stream = stream
        self._log = log

    def write(self, value):
        result = self._stream.write(value)
        self._stream.flush()
        self._log.write(value)
        self._log.flush()
        return len(value) if result is None else result

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def isatty(self):
        return self._stream.isatty()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextmanager
def _progress_log(path):
    if path is None:
        yield
        return
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as log:
        stdout = _TeeStream(sys.stdout, log)
        stderr = _TeeStream(sys.stderr, log)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            yield


class NUTS:
    """HMC-first runner with built-in pilot parameterization selection."""

    def __init__(self, model_or_target, config: NUTSConfig | None = None, **options):
        if config is not None and options:
            raise TypeError("provide NUTSConfig or keyword options, not both")
        self.subject = model_or_target
        self.config = config or NUTSConfig(**options)
        if self.config.x64:
            import jax

            jax.config.update("jax_enable_x64", True)

    def _compile(self, parameterization, *, conditional=None, initial_values=None):
        if isinstance(self.subject, CompiledTarget):
            if conditional is not None or initial_values is not None:
                raise TypeError("a precompiled target cannot be reparameterized")
            return self.subject
        return self.subject.compile(
            parameterization=parameterization,
            conditional_parallax=conditional,
            initial_values=initial_values,
        )

    @staticmethod
    def _chain_initial_positions(initial, chains):
        initial = np.asarray(initial, dtype=float)
        if chains == 1:
            return initial
        offsets = np.linspace(-0.5, 0.5, chains, dtype=float)[:, None] * 1e-3
        signs = np.where(np.arange(initial.size)[None, :] % 2, -1.0, 1.0)
        return np.broadcast_to(initial, (chains, initial.size)).copy() + offsets * signs

    def _run_once(
        self,
        target,
        *,
        role,
        warmup,
        samples,
        chains,
        seed,
        target_accept,
        initial=None,
        progress_bar=None,
    ):
        import jax
        from numpyro.infer import MCMC, NUTS as NumPyroNUTS

        check_position = target.initial_position if initial is None else np.asarray(initial)
        check = target.check_gradients(check_position)
        if not check.finite:
            raise RuntimeError(
                "initial HMC target or gradient is non-finite; "
                f"log_density={check.log_density}, gradient={check.gradient}"
            )
        kernel = NumPyroNUTS(
            potential_fn=(
                target.callback_potential_fn
                if self.config.potential_evaluation == "callback"
                else target.potential_fn
            ),
            target_accept_prob=float(target_accept),
            max_tree_depth=self.config.max_tree_depth,
            dense_mass=self.config.dense_mass,
        )
        mcmc = MCMC(
            kernel,
            num_warmup=int(warmup),
            num_samples=int(samples),
            num_chains=int(chains),
            chain_method=self.config.chain_method,
            progress_bar=self.config.progress_bar if progress_bar is None else progress_bar,
        )
        initial = self._chain_initial_positions(check_position, chains)
        with _progress_log(self.config.progress_log_path):
            print(
                f"[moasarc] role={role} chains={chains} warmup={warmup} "
                f"samples={samples} seed={seed}",
                file=sys.stderr,
                flush=True,
            )
            mcmc.run(
                jax.random.PRNGKey(int(seed)),
                init_params=initial,
                extra_fields=("diverging", "num_steps", "accept_prob"),
            )
        positions = np.asarray(mcmc.get_samples(group_by_chain=True))
        physical = target.decode_samples(positions)
        extra = {
            name: np.asarray(value)
            for name, value in mcmc.get_extra_fields(group_by_chain=True).items()
        }
        diagnostics = _diagnostics(physical, extra)
        diagnostics["potential_evaluation"] = self.config.potential_evaluation
        return HMCAttempt(
            role=role,
            target=target,
            sampler_positions=positions,
            samples=physical,
            extra_fields=extra,
            target_accept=float(target_accept),
            diagnostics=diagnostics,
            mcmc=mcmc,
        )

    def run(self):
        config = self.config
        parameterization = config.parameterization
        attempts = []
        conditional = None
        requested_initial = dict(config.init_param)

        is_precompiled = isinstance(self.subject, CompiledTarget)
        parameter_names = (
            set(self.subject.physical_names)
            if is_precompiled
            else {parameter.name for parameter in self.subject._parameters}
        )
        unknown_initial = sorted(set(requested_initial) - parameter_names)
        if unknown_initial:
            raise ValueError(
                "init_param refers to unknown model parameters: "
                + ", ".join(unknown_initial)
            )
        event = None if is_precompiled else getattr(self.subject, "event", None)
        sky = getattr(event, "sky", None)
        needs_parallax_pilot = (
            not is_precompiled
            and parameterization.parallax in {"auto", "lb_conditional"}
            and {"piEN", "piEE"}.issubset(parameter_names)
            and sky is not None
            and config.pilot_warmup > 0
            and config.pilot_samples > 0
        )

        if needs_parallax_pilot:
            direct_config = replace(parameterization, parallax="direct")
            pilot_target = self._compile(
                direct_config,
                initial_values=requested_initial or None,
            )
            pilot = self._run_once(
                pilot_target,
                role="parallax-pilot",
                warmup=config.pilot_warmup,
                samples=config.pilot_samples,
                chains=1,
                seed=config.seed,
                target_accept=config.target_accept,
                progress_bar=config.progress_bar,
            )
            attempts.append(pilot)
            use_conditional = parameterization.parallax == "lb_conditional" or parallax_is_ring_like(
                pilot.samples["piEN"], pilot.samples["piEE"]
            )
            if use_conditional:
                basis = galactic_tangent_basis(sky.ra_deg, sky.dec_deg)
                conditional = fit_conditional_parallax(
                    pilot.samples["piEN"],
                    pilot.samples["piEE"],
                    basis_lb_from_ne=basis,
                    harmonics=parameterization.conditional_harmonics,
                )
                production_config = replace(parameterization, parallax="lb_conditional")
            else:
                production_config = replace(parameterization, parallax="direct")
            pilot_initial = {
                name: float(np.median(values))
                for name, values in pilot.samples.items()
                if name in parameter_names and np.asarray(values).ndim == 2
            }
            initial_values = pilot_initial
            if requested_initial:
                # Source/blend fluxes and theta_star depend on the nonlinear
                # physical start.  Recompute those suggestions at an explicit
                # init_param instead of pairing them with pilot medians from a
                # different lens model.  Independent error-scale starts can
                # safely be retained.
                nonlinear_requested = any(
                    not name.startswith(("Fs_", "Fb_", "log_k_"))
                    for name in requested_initial
                )
                if nonlinear_requested:
                    initial_values = {
                        name: value
                        for name, value in initial_values.items()
                        if not name.startswith(("Fs_", "Fb_"))
                        and name != "theta_star"
                    }
                initial_values.update(requested_initial)
        else:
            production_config = parameterization
            if production_config.parallax == "auto":
                production_config = replace(production_config, parallax="direct")
            initial_values = requested_initial or None

        target = self._compile(
            production_config,
            conditional=conditional,
            initial_values=initial_values,
        )
        initial = (
            target.encode(requested_initial)
            if is_precompiled and requested_initial
            else target.initial_position
        )
        production = self._run_once(
            target,
            role="production",
            warmup=config.num_warmup,
            samples=config.num_samples,
            chains=config.num_chains,
            seed=config.seed + 1,
            target_accept=config.target_accept,
            initial=initial,
        )
        attempts.append(production)

        current = production
        for retry in range(config.max_retries):
            if current.divergence_fraction <= config.divergence_threshold:
                break
            next_accept = min(
                0.99,
                current.target_accept + config.retry_target_accept_step,
            )
            medians = {
                name: float(np.median(values))
                for name, values in current.samples.items()
                if name in target.physical_names and np.asarray(values).ndim == 2
            }
            retry_initial = target.encode(medians)
            current = self._run_once(
                target,
                role=f"retry-{retry + 1}",
                warmup=config.num_warmup,
                samples=config.num_samples,
                chains=config.num_chains,
                seed=config.seed + 2 + retry,
                target_accept=next_accept,
                initial=retry_initial,
            )
            attempts.append(current)

        selected = min(
            [attempt for attempt in attempts if attempt.role != "parallax-pilot"],
            key=lambda attempt: (attempt.divergence_fraction, -attempt.target_accept),
        )
        return HMCResult(
            samples=selected.samples,
            sampler_positions=selected.sampler_positions,
            extra_fields=selected.extra_fields,
            diagnostics=selected.diagnostics,
            parameterization=selected.target.parameterization.metadata(),
            attempts=attempts,
            mcmc=selected.mcmc,
        )


def _diagnostics(samples, extra_fields):
    from numpyro.diagnostics import summary

    try:
        result = summary(samples, group_by_chain=True)
        normalized = {
            name: {
                key: float(value) if np.ndim(value) == 0 else np.asarray(value)
                for key, value in values.items()
            }
            for name, values in result.items()
        }
    except (AssertionError, ValueError):
        normalized = {}
    diverging = np.asarray(extra_fields.get("diverging", []), dtype=bool)
    num_steps = np.asarray(extra_fields.get("num_steps", []), dtype=float)
    accept_prob = np.asarray(extra_fields.get("accept_prob", []), dtype=float)
    return {
        "parameters": normalized,
        "divergences": int(np.count_nonzero(diverging)),
        "divergence_fraction": float(np.mean(diverging)) if diverging.size else 0.0,
        "mean_num_steps": float(np.mean(num_steps)) if num_steps.size else float("nan"),
        "mean_accept_prob": float(np.mean(accept_prob)) if accept_prob.size else float("nan"),
    }


__all__ = ["HMCAttempt", "HMCResult", "NUTS", "NUTSConfig"]
