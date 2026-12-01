"""Importance-weight effective-sample-size utilities for LAPS-SMC tempering.

These two functions implement the adaptive-tempering machinery shared by the
pilot distillation stage (plan section 3.3: the training-tempering search for
``eta_k``) and the production SMC stage (plan section 2.3: the adaptive search
for the next temperature ``lambda'``).  Both stages solve the same scalar
problem -- find the largest exponent ``t`` such that reweighting by
``exp(t * h)`` retains a target effective sample size -- so the code lives
here once instead of being duplicated.
"""

from __future__ import annotations

import numpy as np

__all__ = ["importance_ess", "bisect_for_target_ess"]


def importance_ess(log_weights) -> float:
    """Effective sample size ``(sum w)^2 / sum(w^2)`` of raw log weights.

    The computation is stabilised by subtracting the maximum log weight
    before exponentiating, so arbitrarily large or small unnormalised
    ``log_weights`` never overflow or underflow.  Entries equal to ``-inf``
    contribute zero weight.  Degenerate inputs whose maximum is not finite
    (empty input, all ``-inf``, or any ``nan``/``+inf`` entry) return ``0.0``.
    """
    log_weights = np.asarray(log_weights, dtype=float)
    if log_weights.ndim != 1:
        raise ValueError("log_weights must be a 1-D array")
    if log_weights.size == 0:
        return 0.0
    peak = np.max(log_weights)
    if not np.isfinite(peak):
        # All -inf (zero total weight), or a nan/+inf poisoning the batch:
        # there is no usable normalised weight vector, so report zero ESS.
        return 0.0
    weights = np.exp(log_weights - peak)
    total = weights.sum()
    return float(total * total / np.square(weights).sum())


def bisect_for_target_ess(
    h,
    target_ess,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    tol: float = 1.0e-6,
    max_iter: int = 100,
) -> float:
    """Largest ``t`` in ``[lo, hi]`` with ``importance_ess(t * h) >= target_ess``.

    ``h`` is ``log gamma_star(u_i) - log q0(u_i)`` (or its distillation
    analogue) for a batch of particles.  Serves both the training-tempering
    search for ``eta_k`` and the production adaptive-tempering search for the
    next ``lambda'``.

    Validity of bisection rests on the assumption that
    ``t -> importance_ess(t * h)`` is non-increasing for ``t >= 0``: a larger
    exponent concentrates the normalised weights on the particles with the
    largest ``h``, lowering the ESS.  This holds generically (it is exact for
    the log-normal heuristic and empirically robust), but is not a theorem for
    arbitrary ``h``; a pathological ``h`` could produce small non-monotonic
    wiggles, in which case bisection still returns a point achieving the
    target ESS, merely not necessarily the supremum.

    Raises ``ValueError`` if even ``t = lo`` cannot reach ``target_ess``
    (e.g. ``target_ess > len(h)``, since at ``t = 0`` all weights are equal
    and the ESS equals the particle count).
    """
    h = np.asarray(h, dtype=float)
    if h.ndim != 1:
        raise ValueError("h must be a 1-D array")
    if np.any(np.isnan(h)):
        raise ValueError("h contains nan")
    if not lo < hi:
        raise ValueError("bisection requires lo < hi")

    def ess_at(t):
        if t == 0.0:
            # exp(0 * h) = 1 for every particle by SMC convention, including
            # h = -inf entries (0 * inf would otherwise evaluate to nan).
            return float(h.size)
        return importance_ess(t * h)

    ess_lo = ess_at(lo)
    if ess_lo < target_ess:
        raise ValueError(
            f"target_ess={target_ess} is unreachable: ESS at t={lo} is only "
            f"{ess_lo} (at t=0 the ESS equals the particle count {h.size})"
        )
    if ess_at(hi) >= target_ess:
        # Even the full step keeps enough effective samples (low-variance h);
        # the answer is the upper endpoint, no bisection needed.
        return float(hi)

    feasible, infeasible = float(lo), float(hi)
    for _ in range(int(max_iter)):
        midpoint = 0.5 * (feasible + infeasible)
        if ess_at(midpoint) >= target_ess:
            feasible = midpoint
        else:
            infeasible = midpoint
        if infeasible - feasible <= tol:
            break
    # Return the feasible endpoint: it is guaranteed to satisfy the target
    # and lies within tol of the boundary.
    return feasible
