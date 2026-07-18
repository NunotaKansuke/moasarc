"""Pareto-k-hat / PSIS tail diagnostic for LAPS-SMC pilot stopping (plan 3.6, 12).

Each pilot iteration draws held-out particles ``u_i ~ q_k`` and forms the
importance-style log-ratios ``h_i = log gamma_star(u_i) - log q_k(u_i)``
(see ``ess.py``'s ``importance_ess``/``bisect_for_target_ess``, which consume
the same ``h``). Alongside the direct ESS, the plan calls for a Pareto
k-hat diagnostic: fit a generalized Pareto distribution (GPD) to the tail of
the (exponentiated) importance weights and inspect its shape parameter. A
large shape parameter means the tail is so heavy that a handful of particles
dominate the weight mass, i.e. ``q_k`` does not cover the target's tail well
-- exactly the "reference overfit" / "support hole" failure mode the plan
warns about (section 13).

``arviz.stats.psislw`` implements the closely related PSIS-LOO diagnostic,
but it does not fit this module's contract: its tail size is an internal,
fixed formula (``ceil(min(0.2 * n, 3 * sqrt(n)))``) with no way to pass the
``tail_fraction`` this API exposes, and it is designed around smoothing +
renormalising log weights for LOO-CV rather than returning a bare shape
parameter for a single 1-D vector. So this module fits the GPD directly with
``scipy.stats.genpareto.fit`` (plain MLE -- the plan explicitly allows this
simpler route over the quantile-based Zhang & Stephens 2009 estimator).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import genpareto

__all__ = ["pareto_k_hat", "psis_diagnostic"]

# Vehtari et al., "Pareto Smoothed Importance Sampling", 2024 (cited in the
# plan's references): k_hat < 0.5 is good, [0.5, 0.7) is borderline, >= 0.7
# means the importance-weighted estimate is unreliable.
_WARN_THRESHOLD = 0.5
_BAD_THRESHOLD = 0.7

# Need a handful of tail points for genpareto.fit to be meaningful at all;
# below this we simply widen the tail up to the full sample (see below).
_MIN_TAIL_SIZE = 5


def pareto_k_hat(log_weights, *, tail_fraction: float = 0.2) -> float:
    """Fit a generalized Pareto distribution to the tail of importance weights.

    ``log_weights`` are raw (unnormalised) log importance weights, e.g. the
    ``h_i`` of plan section 3.6. The top ``tail_fraction`` of the
    (exponentiated, shifted-for-stability) weights are treated as the tail;
    a GPD is fit to their excess over the tail threshold via
    ``scipy.stats.genpareto.fit`` (location fixed at 0, since the excesses
    are already threshold-relative). Returns the fitted shape parameter
    ``k_hat`` as a float.

    Degenerate/small-N handling (mirrors ``importance_ess`` in ``ess.py``):

    - Empty input, or a batch whose maximum is not finite (all ``-inf``, or
      a ``nan``/``+inf`` poisoning the batch): there is no usable weight
      vector to diagnose, so this returns ``0.0`` ("no detected problem").
    - A numerically flat tail (all weights effectively equal, e.g. ``h`` all
      zero): a uniform proposal/target ratio has no tail to speak of, so
      this also returns ``0.0`` rather than letting a degenerate GPD fit
      produce a meaningless shape parameter.
    - Fewer than ``_MIN_TAIL_SIZE`` points requested by ``tail_fraction``:
      the tail is widened (up to the full sample) so the fit has enough
      points to be well-defined; this never raises for small ``N``.
    """
    log_weights = np.asarray(log_weights, dtype=float)
    if log_weights.ndim != 1:
        raise ValueError("log_weights must be a 1-D array")
    n = log_weights.size
    if n == 0:
        return 0.0

    peak = np.max(log_weights)
    if not np.isfinite(peak):
        return 0.0

    # Shift so the largest weight is exp(0) == 1; only relative magnitudes
    # matter for the GPD shape fit.
    weights = np.exp(log_weights - peak)

    tail_size = int(np.ceil(tail_fraction * n))
    tail_size = min(max(tail_size, _MIN_TAIL_SIZE), n)

    sorted_weights = np.sort(weights)
    tail = sorted_weights[-tail_size:]
    # Threshold is the largest weight excluded from the tail (or, if the
    # tail is the whole sample because N is tiny, the sample minimum).
    threshold = sorted_weights[-tail_size - 1] if tail_size < n else sorted_weights[0]
    exceedances = tail - threshold

    spread = exceedances[-1] - exceedances[0]
    if spread <= 1.0e-12 * max(1.0, exceedances[-1]):
        # Tail is numerically flat -- no heavy-tail pathology to fit.
        return 0.0

    shape, _loc, _scale = genpareto.fit(exceedances, floc=0.0)
    return float(shape)


def psis_diagnostic(log_weights, *, tail_fraction: float = 0.2) -> dict:
    """Compute ``k_hat`` and classify it against the standard PSIS thresholds.

    Returns ``{"k_hat": float, "status": "good" | "warn" | "bad"}`` where
    (Vehtari et al. 2024, as cited in the plan): ``k_hat < 0.5`` is
    ``"good"`` (reliable importance weights), ``0.5 <= k_hat < 0.7`` is
    ``"warn"`` (borderline tail coverage), and ``k_hat >= 0.7`` is ``"bad"``
    (the proposal's tail coverage of the target is unreliable).
    """
    k_hat = pareto_k_hat(log_weights, tail_fraction=tail_fraction)
    if k_hat >= _BAD_THRESHOLD:
        status = "bad"
    elif k_hat >= _WARN_THRESHOLD:
        status = "warn"
    else:
        status = "good"
    return {"k_hat": k_hat, "status": status}
