"""Automatic planning for the nested (multiple-time-step) NUTS integrator.

The exact force is split into a slow group (expensive terms, evaluated once
per outer step) and a fast group (priors, chart Jacobian and the remaining
cheap terms, integrated with ``m`` inner leapfrog steps).  Any split samples
the same posterior; the plan only decides how much work the trajectory costs.
Everything is derived from measurements at compile time:

* per-term cost: wall time of the term's value-and-gradient;
* per-group stiffness: largest eigenvalue of the Hessian in the sampler's
  mass-matrix-whitened coordinates (power iteration), which sets the leapfrog
  stability limit ``eps < 2 / sqrt(lambda)``;
* the split and ``m`` that minimise the modelled cost per unit trajectory time
  ``(c_slow + m c_fast) / eps`` with ``eps = 1/sqrt(lambda_slow)`` and
  ``m = ceil(eps sqrt(lambda_fast))`` (a factor two inside the stability limit).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import numpy as np


@dataclass(frozen=True)
class MultiStepPlan:
    substeps: int
    slow_terms: tuple
    step_reference: float | None
    candidates: list = field(default_factory=list)

    def metadata(self):
        return {
            "substeps": self.substeps,
            "slow_terms": list(self.slow_terms),
            "step_reference": self.step_reference,
            "candidates": self.candidates,
        }


def _timed(function, argument, repeats=3):
    function(argument)  # compile
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        result = function(argument)
        try:
            result.block_until_ready()
        except AttributeError:
            pass
        best = min(best, time.perf_counter() - start)
    return best


def _largest_eigenvalue(gradient, position, chol, *, exact, iterations=30, fd_step=0.05, seed=0):
    """Largest |eigenvalue| of ``chol^T H chol`` at ``position``."""

    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    n = position.size
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    position = jnp.asarray(position)

    def hvp(direction):
        direction = jnp.asarray(chol @ direction)
        if exact:
            product = jax.jvp(gradient, (position,), (direction,))[1]
        else:
            product = (
                gradient(position + fd_step * direction)
                - gradient(position - fd_step * direction)
            ) / (2.0 * fd_step)
        return chol.T @ np.asarray(product)

    eigenvalue = 0.0
    for _ in range(iterations):
        w = hvp(v)
        norm = np.linalg.norm(w)
        if not np.isfinite(norm) or norm == 0.0:
            return float("nan")
        eigenvalue = float(v @ w)
        v = w / norm
    return abs(eigenvalue)


def _group_stiffness(potential, positions, chol):
    import jax

    gradient = jax.jit(jax.grad(potential))
    values = []
    for position in positions:
        try:
            lam = _largest_eigenvalue(gradient, position, chol, exact=True)
            if not np.isfinite(lam):
                raise FloatingPointError
        except Exception:
            lam = _largest_eigenvalue(gradient, position, chol, exact=False)
        if np.isfinite(lam):
            values.append(lam)
    return max(values) if values else float("nan")


def plan_multi_step(
    target,
    inverse_mass_matrix=None,
    *,
    position=None,
    positions=None,
    tail_draws=128,
    tail_scale=1.0,
    max_substeps=256,
    slow_probes=5,
    seed=0,
):
    import jax

    position = np.asarray(
        target.initial_position if position is None else position, dtype=float
    )
    n = position.size
    if inverse_mass_matrix is None:
        inverse_mass = np.eye(n)
    else:
        inverse_mass = np.asarray(inverse_mass_matrix, dtype=float)
        inverse_mass = np.diag(inverse_mass) if inverse_mass.ndim == 1 else inverse_mass
    chol = np.linalg.cholesky(inverse_mass)
    rng = np.random.default_rng(seed)
    given = [np.asarray(item, dtype=float) for item in (positions or ())]
    positions = given if given else [position]
    for _ in range(0 if given else int(tail_draws)):
        trial = position + tail_scale * chol @ rng.normal(size=n)
        value = float(target.value_and_grad(trial)[0])
        if np.isfinite(value):
            positions.append(trial)

    labels = target.term_labels
    base = target.build_group_potential(lambda label: False)
    base_cost = _timed(jax.jit(jax.grad(base)), position)
    costs = {}
    for label in labels:
        group = target.build_group_potential(lambda name, label=label: name == label)
        costs[label] = max(_timed(jax.jit(jax.grad(group)), position) - base_cost, 0.0)
    ordered = sorted(labels, key=lambda label: -costs[label])

    candidates = []
    plain_bound = None
    term_stiffness = {}
    cheap_cost = 0.5 * max(costs.values())
    for k in range(len(ordered) + 1):
        slow = tuple(ordered[:k])
        fast = tuple(ordered[k:])
        fast_cost = base_cost + sum(costs[label] for label in fast)
        slow_cost = sum(costs[label] for label in slow)
        fast_potential = target.build_group_potential(lambda name, fast=fast: name in fast)
        lam_fast = _group_stiffness(fast_potential, positions, chol)
        if k == 0:
            # plain leapfrog: one group, evaluated once per step.  The
            # whole-target spectral norm is bounded by the sum of the group
            # norms (triangle inequality), which is robust against the power
            # iteration missing a stiff direction of the full Hessian; it is
            # filled in below once the split norms are known.
            step, cost, m = None, None, 1
        else:
            # slow-group stiffness: triangle bound over per-term norms, each
            # probed at as many positions as its own cost allows (the cheap
            # terms get every probe position, the expensive likelihood a few).
            lam_slow = 0.0
            for label in slow:
                if label not in term_stiffness:
                    count = len(positions) if costs[label] < cheap_cost else slow_probes
                    term_stiffness[label] = _group_stiffness(
                        _without_base(target, (label,), base), positions[:count], chol
                    )
                lam_slow += term_stiffness[label]
            step = 1.0 / math.sqrt(lam_slow)
            m = max(1, math.ceil(step * math.sqrt(lam_fast)))
            cost = (slow_cost + m * fast_cost) / step
        if k > 0:
            bound = lam_fast + lam_slow
            plain_bound = bound if plain_bound is None else min(plain_bound, bound)
        if m > max_substeps:
            continue
        candidates.append(
            {
                "slow_terms": list(slow),
                "substeps": m,
                "step_reference": step,
                "lambda_fast": lam_fast,
                "cost_per_unit_time": cost,
                "fast_cost": fast_cost,
                "slow_cost": slow_cost,
            }
        )
    plain = candidates[0]
    if plain_bound is not None:
        lam_plain = max(plain["lambda_fast"], plain_bound)
        plain["lambda_fast"] = lam_plain
        plain["step_reference"] = 1.0 / math.sqrt(lam_plain)
        plain["cost_per_unit_time"] = plain["fast_cost"] / plain["step_reference"]
    else:
        plain["step_reference"] = 1.0 / math.sqrt(plain["lambda_fast"])
        plain["cost_per_unit_time"] = plain["fast_cost"] * math.sqrt(plain["lambda_fast"])
    best = min(candidates, key=lambda item: item["cost_per_unit_time"])
    plain = candidates[0]
    if best["slow_terms"] == [] or best["substeps"] == 1:
        return MultiStepPlan(1, (), plain["step_reference"], candidates)
    return MultiStepPlan(
        best["substeps"],
        tuple(best["slow_terms"]),
        best["step_reference"],
        candidates,
    )


def _without_base(target, slow, base):
    """Potential of the slow terms alone (group potential minus the base)."""

    group = target.build_group_potential(lambda name: name in slow)
    return lambda x: group(x) - base(x)
