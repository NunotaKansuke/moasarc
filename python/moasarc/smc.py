"""Tempered sequential Monte Carlo with branch-specific NumPyro NUTS."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class SMCConfig:
    """Tempering and posterior particle updates.

    The production run keeps `posterior_sweeps` populations at beta=1,
    including the population from the last tempering stage.
    `ess_target` controls increments and `resample_threshold` controls when
    the current, potentially unequal particle weights are resampled.

    With starts and no explicit NUTSConfig, `num_warmup`, `pilot_samples`,
    `target_accept` and `max_tree_depth` configure the default branch fits.
    `max_tree_depth` also controls each rejuvenation trajectory.
    """

    num_particles: int = 256
    num_warmup: int = 256
    pilot_samples: int = 128
    posterior_sweeps: int = 2
    flow_steps: int = 200
    rejuvenation_steps: int = 2
    target_accept: float = 0.9
    max_tree_depth: int = 8
    ess_target: float = 0.8
    resample_threshold: float = 0.5
    max_stages: int = 128
    seed: int = 0
    progress_bar: bool = True
    output_dir: str | Path | None = None

    def __post_init__(self):
        for name in ("num_particles", "num_warmup", "pilot_samples", "posterior_sweeps",
                     "flow_steps", "rejuvenation_steps", "max_tree_depth", "max_stages"):
            value = getattr(self, name)
            minimum = 2 if name in ("num_particles", "pilot_samples") else 1
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not 0 < self.ess_target < 1 or not 0 < self.resample_threshold <= 1:
            raise ValueError("require 0 < ess_target < 1 and 0 < resample_threshold <= 1")
        if not 0.5 < self.target_accept < 1.0 or self.max_tree_depth > 15:
            raise ValueError("require 0.5 < target_accept < 1 and max_tree_depth <= 15")
        if not isinstance(self.seed, (int, np.integer)) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


@dataclass(frozen=True)
class SMCStage:
    """Stage diagnostics. Depth hits count the full leapfrog budget.

    A U-turn on the last doubling also counts as a depth hit.
    """

    beta: float
    log_evidence_increment: float
    weight_ess: float
    resampled: bool
    unique_ancestors: int
    reference_accepts: int
    nuts_transitions: int
    divergences: int
    depth_hits: int
    leapfrogs: int
    mean_acceptance: float | None
    correction_rejections: int
    nuts_moves: int
    seconds: float


@dataclass(frozen=True)
class SMCResult:
    """Weighted physical draws, with normalized weights in sample order.

    Component labels refer to the reference mixture, which can overlap in
    sampler space. Compute physical mode probabilities by summing weights
    over the desired physical regions, e.g. `weights[samples["s"] > 1].sum()`.
    `branch_results` holds the NUTS fits used to train the reference mixture.
    `pilots` describes the reference components in label order, with zero-based
    branch and chain indices. `log_evidence` estimates the log normalizer of
    the supplied target, including any normalization constants it contains.
    """

    samples: dict[str, np.ndarray]
    sampler_positions: np.ndarray
    weights: np.ndarray
    component_labels: np.ndarray
    log_density: np.ndarray
    log_evidence: float
    stages: tuple[SMCStage, ...]
    pilots: tuple[dict, ...]
    diagnostics: dict
    branch_results: tuple = field(default=(), repr=False)


class _Population(NamedTuple):
    position: np.ndarray
    log_target: np.ndarray
    log_components: np.ndarray
    label: np.ndarray


def _fit_branches(target, starts, nuts_config, config, rng, output):
    from .hmc import NUTS, NUTSConfig

    if nuts_config is None:
        nuts_config = NUTSConfig(
            num_chains=1, num_warmup=config.num_warmup, num_samples=config.pilot_samples,
            target_accept=config.target_accept, max_tree_depth=config.max_tree_depth,
            initialization="local", chain_method="sequential", potential_evaluation="inline", max_retries=0,
            progress_bar=config.progress_bar,
        )
        seeds = rng.integers(2**31 - 1, size=len(starts))
    elif len(starts) == 1:
        seeds = (nuts_config.seed,)
    else:
        seeds = [sequence.generate_state(1)[0]
                 for sequence in np.random.SeedSequence(nuts_config.seed).spawn(len(starts))]

    if nuts_config.num_samples < 2:
        raise ValueError("each branch chain needs at least two posterior draws to fit a flow")
    if len(starts) * nuts_config.num_chains > config.num_particles:
        raise ValueError("provide at least one SMC particle per branch chain")
    branch_root = output if nuts_config.output_dir == "auto" else nuts_config.output_dir
    directories = [None if branch_root is None else branch_root / f"pilot-{i}" for i in range(len(starts))]
    for directory in directories:
        if directory is not None and directory.exists():
            raise FileExistsError(f"branch output already exists: {directory}")

    def branch_log(path, index):
        if path is None or len(starts) == 1:
            return path
        return path.with_name(f"{path.stem}.branch-{index + 1}{path.suffix}")

    results = []
    for index, (start, seed, directory) in enumerate(zip(starts, seeds, directories, strict=True)):
        if config.progress_bar:
            print(f"[moasarc] SMC branch {index + 1}/{len(starts)} NUTS", file=sys.stderr, flush=True)
        branch_config = replace(
            nuts_config, init_positions=start, seed=int(seed), output_dir=directory,
            progress_log_path=branch_log(nuts_config.progress_log_path, index),
            iteration_log_path=branch_log(nuts_config.iteration_log_path, index),
        )
        results.append(NUTS(target, branch_config).run())
    return tuple(results)


def _completed_attempt(result):
    from .hmc import HMCResult

    if not isinstance(result, HMCResult):
        raise TypeError("each branch result must be a completed HMCResult")
    for attempt in result.attempts:
        if attempt.mcmc is result.mcmc:
            return attempt
    raise ValueError("branch result has no selected NUTS attempt")


def _branch_chains(attempt, target, branch_index):
    if attempt.target is not target:
        raise ValueError("all branch results must use the same compiled target and sampler chart")
    positions = np.asarray(attempt.sampler_positions)
    count, draws, dimension = positions.shape
    if draws < 2 or dimension != target.dimension or not np.isfinite(positions).all():
        raise ValueError("each branch chain needs at least two finite posterior draws in the common chart")
    adaptation = attempt.adaptation
    if not adaptation.get("available"):
        raise ValueError("branch result has no frozen NUTS adaptation")
    cadence_report = attempt.diagnostics.get("cadence", {"mode": "full"})
    reports = cadence_report.get("chains", (cadence_report,) * count)
    cadences = attempt.cadence_proposals or (None,) * count
    steps = np.asarray(adaptation["step_size"]).reshape(count)
    metrics = np.asarray(adaptation["inverse_mass_matrix"])
    if np.ndim(adaptation["step_size"]) == 0:
        metrics = metrics[None, ...]
    for index, (samples, metric, step, cadence, report) in enumerate(zip(
        positions, metrics, steps, cadences, reports, strict=True,
    )):
        if cadence is None and report.get("mode") != "full":
            raise ValueError("branch result did not retain its cadence proposal; run that branch in-process with jobs=1")
        inverse_mass = np.diag(metric) if metric.ndim == 1 else metric
        if not np.isfinite(inverse_mass).all() or not np.isfinite(step) or step <= 0:
            raise ValueError("branch NUTS returned a nonfinite metric or invalid step size")
        yield samples, inverse_mass, float(step), cadence, {
            "branch_index": branch_index, "chain_index": index,
            "draws": draws, "step_size": float(step), "inverse_mass_matrix": inverse_mass.tolist(),
            "divergences": int(np.count_nonzero(attempt.extra_fields["diverging"][index])),
            "cadence": report,
        }


def _log_conditional_ess(log_weights, log_ratio, delta):
    increment = delta * log_ratio
    # log_weights is normalized. This returns log(CESS / num_particles).
    return 2 * logsumexp(log_weights + increment) - logsumexp(log_weights + 2 * increment)


def _temperature(beta, log_weights, log_ratio, fraction):
    threshold = np.log(fraction)
    if _log_conditional_ess(log_weights, log_ratio, 1.0 - beta) >= threshold:
        return 1.0
    lo, hi = beta, 1.0
    for _ in range(40):
        midpoint = (lo + hi) / 2
        if _log_conditional_ess(log_weights, log_ratio, midpoint - beta) >= threshold:
            lo = midpoint
        else:
            hi = midpoint
    if lo <= beta:
        raise RuntimeError(f"SMC could not increase beta above {beta:.12g}")
    return lo


def _resample(population, log_weights, ancestors, rng):
    # Keep each component contiguous in the systematic resampling CDF.
    order = np.argsort(np.asarray(population.label), kind="stable")
    cumulative = np.cumsum(np.exp(log_weights[order]))
    cumulative /= cumulative[-1]
    grid = (rng.random() + np.arange(len(order))) / len(order)
    parents = order[np.searchsorted(cumulative, grid, side="right")]
    return _Population(*(values[parents] for values in population)), ancestors[parents]


def _kernels(target, distributions, inverse_masses, step_sizes, depth, *, cadences=(), rejuvenation_steps=1):
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp as jax_logsumexp
    from numpyro.infer.hmc import hmc

    inverse_masses = jnp.asarray(inverse_masses)
    step_sizes = jnp.asarray(step_sizes)
    n_components = len(distributions)
    proposals = tuple(
        target.log_density if cadence is None else cadence.log_density
        for cadence in (cadences or (None,) * n_components)
    )
    unique_proposals = tuple(dict.fromkeys(proposals))
    proposal_indices = jnp.asarray([unique_proposals.index(proposal) for proposal in proposals])

    def components(position):
        return jnp.stack([dist.log_prob(position) for dist in distributions], axis=-1) - np.log(n_components)

    def evaluate(position):
        return target.log_density(position), components(position)

    def draw(key, labels):
        keys = jax.random.split(key, n_components)
        candidates = jnp.stack([dist.sample(subkey, labels.shape) for dist, subkey in zip(distributions, keys)])
        positions = candidates[labels, jnp.arange(labels.size)]
        lp, lr = jax.lax.map(evaluate, positions)
        return _Population(positions, lp, lr, labels)

    def potential(beta, label):
        def value(position):
            approximate = jax.lax.switch(proposal_indices[label], unique_proposals, position)
            return -jax.lax.cond(
                beta == 1.0, lambda: approximate,
                lambda: beta * approximate + (1.0 - beta) * jax_logsumexp(components(position)),
            )

        return value

    init, transition = hmc(potential_fn_gen=potential, algo="NUTS")

    def one_transition(inputs, beta):
        position, log_target, log_components, label, key = inputs
        key, correction_key = jax.random.split(key)
        args = (beta, label)
        # Resampling and temperature changes invalidate the previous potential
        # and gradient. Only the frozen step size and metric are reused.
        old = init(
            position, 0, step_size=step_sizes[label], inverse_mass_matrix=inverse_masses[label],
            adapt_step_size=False, adapt_mass_matrix=False, dense_mass=True,
            max_tree_depth=depth, model_args=args, rng_key=key,
        )
        proposal = transition(old, args)
        moved = jnp.any(proposal.z != position)
        proposed_log_target, proposed_components = jax.lax.cond(
            moved, evaluate, lambda _: (log_target, log_components), proposal.z,
        )
        mixture_difference = jax_logsumexp(proposed_components) - jax_logsumexp(log_components)
        exact_difference = beta * (proposed_log_target - log_target) + (1.0 - beta) * mixture_difference
        # One MH step corrects the PEANUTS potential and the state-dependent
        # probability of selecting this frozen metric and interpolation plan.
        routing_difference = proposed_components[label] - log_components[label] - mixture_difference
        log_accept = exact_difference + proposal.potential_energy - old.potential_energy + routing_difference
        accepted = jnp.isfinite(proposed_log_target) & (
            jnp.log(jax.random.uniform(correction_key)) < jnp.minimum(0.0, log_accept)
        )
        return (
            jnp.where(accepted, proposal.z, position),
            jnp.where(accepted, proposed_log_target, log_target),
            jnp.where(accepted, proposed_components, log_components),
            proposal.num_steps, proposal.diverging, proposal.accept_prob, moved & ~accepted, moved & accepted,
        )

    @partial(jax.jit, static_argnames=("with_nuts",))
    def move(population, key, beta, *, with_nuts):
        select_key, draw_key, jump_key, label_key, move_key, order_key = jax.random.split(key, 6)
        n = population.position.shape[0]
        # A global independence MH proposal keeps every reference component
        # available, even if its current population went away in resampling.
        candidate_labels = jax.random.randint(select_key, (n,), 0, n_components)
        candidate = draw(draw_key, candidate_labels)
        new_ratio = candidate.log_target - jax_logsumexp(candidate.log_components, axis=-1)
        log_uniform = jnp.log(jax.random.uniform(jump_key, (n,)))

        def jump(current):
            old_ratio = current.log_target - jax_logsumexp(current.log_components, axis=-1)
            jumped = log_uniform < beta * (new_ratio - old_ratio)
            updated = _Population(
                jnp.where(jumped[:, None], candidate.position, current.position),
                jnp.where(jumped, candidate.log_target, current.log_target),
                jnp.where(jumped[:, None], candidate.log_components, current.log_components),
                current.label,
            )
            return updated, jumped.sum()

        def local(current, key):
            choose_key, transition_key = jax.random.split(key)
            labels = jax.random.categorical(choose_key, current.log_components)
            args = (*current[:3], labels, jax.random.split(transition_key, n))
            pos, lp, lr, steps, div, accept, rejected, moved = jax.lax.map(
                lambda row: one_transition(row, beta), args,
            )
            return _Population(pos, lp, lr, labels), (
                div.sum(), (steps >= 2**depth - 1).sum(), steps.sum(),
                accept.mean(), rejected.sum(), moved.sum(),
            )

        if with_nuts:
            # The kernels are reversible at fixed beta. Averaging the two
            # orders keeps their composition reversible as well.
            jump_first = jax.random.bernoulli(order_key)
            skip = lambda p: (p, jnp.zeros((), dtype=jnp.result_type(int)))
            population, early = jax.lax.cond(jump_first, jump, skip, population)
            population, rows = jax.lax.scan(local, population, jax.random.split(move_key, rejuvenation_steps))
            population, late = jax.lax.cond(jump_first, skip, jump, population)
            div, depth_hits, steps, accept, rejected, moved = rows
            stats = (early + late, n * rejuvenation_steps, div.sum(), depth_hits.sum(),
                     steps.sum(), accept.mean(), rejected.sum(), moved.sum())
        else:
            population, jumps = jump(population)
            stats = (jumps, 0, 0, 0, 0, 0.0, 0, 0)
        label = jax.random.categorical(label_key, population.log_components)
        return population._replace(label=label), stats

    return jax.jit(draw), move


def _stage(beta, increment, ess, resampled, ancestors, kernel_stats, started):
    jumps, transitions, divergences, depth_hits, steps, accept, rejected, moved = map(np.asarray, kernel_stats)
    return SMCStage(
        beta, float(increment), float(ess), resampled, int(len(np.unique(ancestors))),
        int(jumps), int(transitions), int(divergences), int(depth_hits),
        int(steps), float(accept) if transitions else None, int(rejected), int(moved),
        perf_counter() - started,
    )


def run_smc(target, starts, config, *, branch_results=(), nuts_config=None):
    """Combine finished branch fits or run them from starts on one target."""
    import jax

    from ._smc_reference import fit_reference
    from .hmc import _atomic_savez

    if getattr(target.parameterization, "parallax_angle_index", None) is not None:
        raise ValueError("SMC requires a proper sampler density. Use a nonperiodic parallax chart.")
    starts = tuple(np.asarray(start, dtype=float) for start in starts)
    if not starts and not branch_results:
        raise ValueError("provide starts or completed branch results")
    if starts and branch_results:
        raise ValueError("provide starts or completed branch results, not both")
    if len(starts) > config.num_particles:
        raise ValueError("provide at least one particle per start")
    if any(start.shape != (target.dimension,) or not np.isfinite(start).all() for start in starts):
        raise ValueError("every start must be a finite vector in the common sampler coordinates")
    rng = np.random.default_rng(config.seed)
    key = jax.random.PRNGKey(int(rng.integers(2**32)))
    output = Path(config.output_dir) if config.output_dir is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "smc_particles.npz").exists() or any(output.glob("pilot-*")):
            raise FileExistsError("SMC output directory contains a previous run")
    distributions, metrics, step_sizes, cadences, pilots = [], [], [], [], []
    started = perf_counter()
    if starts:
        branch_results = _fit_branches(target, starts, nuts_config, config, rng, output)
    branch_seconds = perf_counter() - started
    chains = [
        chain
        for branch_index, result in enumerate(branch_results)
        for chain in _branch_chains(_completed_attempt(result), target, branch_index)
    ]
    count = config.num_particles
    if len(chains) > count:
        raise ValueError("provide at least one particle per branch chain")
    for draws, metric, step_size, cadence, report in chains:
        key, fit_key = jax.random.split(key)
        reference, reference_report = fit_reference(draws, metric, fit_key, num_steps=config.flow_steps)
        distributions.append(reference)
        metrics.append(metric)
        step_sizes.append(step_size)
        cadences.append(cadence)
        pilots.append(report | {"reference": reference_report})
    pilot_seconds = perf_counter() - started
    draw, move = _kernels(
        target, distributions, metrics, step_sizes, config.max_tree_depth,
        cadences=cadences, rejuvenation_steps=config.rejuvenation_steps,
    )
    labels = np.arange(count) % len(chains)
    key, draw_key = jax.random.split(key)
    population = draw(draw_key, labels)
    log_weights = -np.log(len(chains) * np.bincount(labels)[labels])
    ancestors = np.arange(count)
    initial_finite = np.isfinite(np.asarray(population.log_target))
    if not np.any(initial_finite):
        raise RuntimeError("the fitted reference placed no particles on the posterior support")
    # Account for the reference mass pruned by zero posterior support before
    # solving for the first positive temperature increment.
    log_weights = np.where(initial_finite, log_weights, -np.inf)
    support_log_mass = float(logsumexp(log_weights))
    log_weights -= support_log_mass
    log_evidence = support_log_mass
    if not initial_finite.all():
        population, ancestors = _resample(population, log_weights, ancestors, rng)
        log_weights = np.full(count, -np.log(count))

    stages = []
    beta = 0.0

    def save_stage(row):
        if config.progress_bar:
            nuts = (
                f"acc={row.mean_acceptance:.3f} moved={row.nuts_moves}/{row.nuts_transitions} "
                f"correction_rejects={row.correction_rejections}"
                if row.nuts_transitions else "nuts=skipped"
            )
            print(
                f"[moasarc] SMC {len(stages)} beta={row.beta:.6f} "
                f"ESS={row.weight_ess:.1f}/{count} ref_accept={row.reference_accepts}/{count} "
                f"{nuts} div={row.divergences} at_step_budget={row.depth_hits} "
                f"leapfrogs={row.leapfrogs} {row.seconds:.1f}s",
                file=sys.stderr, flush=True,
            )
        if output is not None:
            _atomic_savez(output / "smc_particles.npz", {
                "sampler_positions": np.asarray(population.position), "weights": np.exp(log_weights),
                "component_labels": np.asarray(population.label), "ancestors": ancestors,
                "log_density": np.asarray(population.log_target), "beta": beta, "log_evidence": log_evidence,
                "log_reference_support_mass": support_log_mass,
                "stages": json.dumps([asdict(stage) for stage in stages]),
            })

    for _ in range(config.max_stages):
        stage_start = perf_counter()
        log_ratio = np.asarray(population.log_target) - logsumexp(np.asarray(population.log_components), axis=-1)
        if not np.isfinite(log_ratio).all():
            raise FloatingPointError("nonfinite SMC target-to-reference log ratio")
        next_beta = _temperature(beta, log_weights, log_ratio, config.ess_target)
        log_weights = log_weights + (next_beta - beta) * log_ratio
        increment = float(logsumexp(log_weights))
        log_evidence += increment
        log_weights -= increment
        ess = float(np.exp(-logsumexp(2 * log_weights)))
        resampled = ess < count * config.resample_threshold
        if resampled:
            population, ancestors = _resample(population, log_weights, ancestors, rng)
            log_weights = np.full(count, -np.log(count))
        beta = next_beta
        key, move_key = jax.random.split(key)
        # The cheap mixture MH move applies at every temperature. Reserve
        # NUTS for rejuvenating replicated particles and drawing cold samples.
        population, kernel_stats = move(population, move_key, beta, with_nuts=resampled or beta == 1.0)
        row = _stage(beta, increment, ess, resampled, ancestors, kernel_stats, stage_start)
        stages.append(row)
        save_stage(row)
        if beta == 1.0:
            break
    else:
        raise RuntimeError(f"SMC reached beta={beta:.6g} before max_stages={config.max_stages}")

    posterior = [population]
    for _ in range(1, config.posterior_sweeps):
        stage_start = perf_counter()
        key, move_key = jax.random.split(key)
        population, kernel_stats = move(population, move_key, beta, with_nuts=True)
        row = _stage(beta, 0, np.exp(-logsumexp(2 * log_weights)), False, ancestors, kernel_stats, stage_start)
        stages.append(row)
        save_stage(row)
        posterior.append(population)

    positions = np.concatenate([p.position for p in posterior])
    weights = np.tile(np.exp(log_weights) / len(posterior), len(posterior))
    result = SMCResult(
        target.decode_samples(positions), positions, weights, np.concatenate([p.label for p in posterior]),
        np.concatenate([p.log_target for p in posterior]), log_evidence, tuple(stages), tuple(pilots),
        {"initial_support_particles": int(initial_finite.sum()), "log_reference_support_mass": support_log_mass,
         "branch_seconds": branch_seconds, "flow_seconds": pilot_seconds - branch_seconds,
         "pilot_seconds": pilot_seconds, "seconds": perf_counter() - started},
        branch_results=tuple(branch_results),
    )
    if output is not None:
        _atomic_savez(output / "smc_posterior.npz", {
            "sampler_positions": result.sampler_positions, "weights": result.weights,
            "component_labels": result.component_labels, "log_density": result.log_density,
            "log_evidence": result.log_evidence, **{f"samples.{name}": v for name, v in result.samples.items()},
        })
    return result
