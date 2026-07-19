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

from .ess import importance_ess

__all__ = ["pareto_k_hat", "psis_diagnostic", "bridge_block_diagnostics"]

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


def bridge_block_diagnostics(model, reference, *, n=2048, rng=None, alternatives=None):
    """Per-block importance-weight bridge diagnostics (H4-1, guardrails 6.2).

    Draws ``n`` samples from ``reference`` and evaluates the bridge factor
    ``h(u) = model.log_prob_batch(u) - reference.log_prob(u)`` -- the same
    quantity ``moasarc.laps.pocomc_adapter.build_bridge_factor`` hands to
    pocoMC. ``reference`` must additionally implement
    ``log_prob_blocks(u) -> {name: (n,) array}`` and
    ``block_arrays(u) -> {name: (n, block_dim) array}`` (both
    :class:`moasarc.laps.reference.ProductReference` and
    :class:`moasarc.laps.structured.StructuredReference` provide these) so
    the *reference* side of ``h`` -- and only the reference side -- can be
    decomposed block by block. ``model.log_prob``/``log_prob_batch`` is the
    single exact-target accumulator (guardrails 1.1) and is never itself
    decomposed here: ``log gamma_star`` is not separable by block, so a
    per-block ``h_b`` does not exist in isolation. What *is* well-defined is
    swapping one block's reference factor for an alternative and
    re-evaluating the same draws under importance reweighting:

        h_alt = h + log q_b(u_b) - log q_b_alt(u_b)

    -- exactly the manual measurement in
    ``tests/test_laps_hybrid_ds.py::test_var_h_block_decomposition_fitted_vs_bad_ds_block``,
    productized here as the optional ``alternatives`` argument.

    Guardrails section 6.2 warns that block variance is **not** additive
    (``Var(h) = sum_b Var(h_b) + 2 sum_{b<c} Cov(h_b, h_c)``) and mandates
    five diagnostics; all five are produced here:

    - per-block variance (``block_variance``, of ``log q_b`` over finite rows)
    - the inter-block covariance matrix (``cov_matrix``, over the vector
      ``(h, log q_b1, log q_b2, ...)`` so both block-block and block-``h``
      covariances are visible -- this is what makes "block variance is not
      additive" checkable: the off-diagonal terms are the ``2 * Cov`` pieces
      guardrails 6.2 warns not to drop)
    - a virtual "one block ideally corrected" ESS: only computable when the
      caller supplies an ``alternatives`` entry for that block (see
      ``block_swap`` below) -- there is no way to define "ideal" without a
      caller-supplied candidate density
    - leave-one-block-out ESS (``leave_one_block_out_ess``)
    - per-block tail diagnostics (``block_tail_pareto_k_hat``)

    Parameters
    ----------
    model : moasarc.Model
        Supplies the exact target via ``model.log_prob_batch``.
    reference : ProductReference | StructuredReference
        Must implement ``sample(n, rng=...)``, ``log_prob(u)``,
        ``log_prob_blocks(u)`` and ``block_arrays(u)``.
    n : int
        Number of draws taken from ``reference``.
    rng : optional
        Forwarded to ``reference.sample`` (and used to build the local
        ``numpy`` generator).
    alternatives : optional dict[str, ReferenceDensity]
        For each provided ``block_name`` (must match a
        ``reference.log_prob_blocks(...)`` key), an alternative block
        density -- same ``.log_prob(u_b)`` duck type as the block itself --
        to swap in via the block-swap reweighting above. This reuses the
        SAME draws (an importance-reweighting estimate), so it is only
        accurate when the alternative has adequate overlap with the
        current block's draws; check ``block_swap[name]["pareto_k_hat"]``
        for that.

    Returns
    -------
    dict
        ``{"n", "n_rejected", "block_names", "h", "block_variance",
        "cov_matrix", "leave_one_block_out_ess",
        "leave_one_block_out_ess_fraction", "block_tail_pareto_k_hat",
        "block_swap"}``. See the source below for the exact structure of
        each entry; the schema is exercised field-by-field by
        ``tests/test_laps_block_diagnostics.py``.

    Judgment calls (heuristics per guardrails section 9, not theorems):

    - **Per-block tail diagnostic**: a per-block Pareto-k-hat of
      ``-log q_b`` alone is not meaningful (it is not an importance ratio).
      Instead this reports ``pareto_k_hat(h)`` *restricted to the rows where
      block b's own draw falls in its own lowest decile*
      (``log q_b(u_b)`` at or below its 10th percentile across the ``n``
      draws) -- i.e. "how does the bridge factor behave specifically among
      block b's own tail draws". This flags which block's tail draws
      correlate with bad bridge behavior; it does not prove block b *causes*
      it (a heavy ``h`` tail can be driven by a different block, or by an
      interaction between blocks).
    - **Leave-one-block-out ESS** is ``importance_ess(h + log q_b(u_b))``:
      the ESS the bridge weights would have if block b's reference factor
      were removed from the denominator (target unchanged). A block whose
      removal *raises* ESS relative to the whole-``h`` ESS
      (``h_summary["ess"]``) is actively hurting: its reference factor is
      fighting the target rather than matching it.
    """
    generator = np.random.default_rng(rng)
    n = int(n)
    draws = np.asarray(reference.sample(n, rng=generator), dtype=float)

    block_logs = reference.log_prob_blocks(draws)
    block_names = list(block_logs.keys())
    block_logs = {name: np.asarray(values, dtype=float) for name, values in block_logs.items()}
    # Reference log-density used for h is the sum of the block contributions
    # (not a separate reference.log_prob(draws) call): this is what keeps the
    # cov_matrix's "h vs blocks" and "block vs block" entries self-consistent
    # (h is *exactly* target - sum_b log q_b, term for term).
    reference_log_prob = np.sum(np.stack(list(block_logs.values()), axis=0), axis=0)

    target_raw = np.asarray(model.log_prob_batch(draws), dtype=float)
    target_finite = np.isfinite(target_raw)
    n_rejected = int(n - int(target_finite.sum()))

    # Non-finite target rows map to h = -inf directly (never nan via
    # inf - inf style arithmetic), mirroring build_bridge_factor.
    h = np.where(target_finite, target_raw - reference_log_prob, -np.inf)
    finite = np.isfinite(h)
    finite_fraction = float(finite.mean()) if n else 0.0

    def _safe_var(values):
        values = np.asarray(values, dtype=float)
        return float(np.var(values)) if values.size else float("nan")

    h_ess = importance_ess(h)
    h_summary = {
        "finite_fraction": finite_fraction,
        "var": _safe_var(h[finite]),
        "ess": h_ess,
        "ess_fraction": (h_ess / n) if n else 0.0,
        "pareto_k_hat": pareto_k_hat(h),
    }

    block_variance = {name: _safe_var(block_logs[name][finite]) for name in block_names}

    # cov_matrix over (h, log q_b1, log q_b2, ...): the off-diagonal entries
    # are exactly the Cov(h_b, h_c)-style cross terms guardrails 6.2 warns
    # must not be dropped when reading block variances.
    labels = ["h"] + block_names
    if int(finite.sum()) >= 2:
        stacked = np.stack([h[finite]] + [block_logs[name][finite] for name in block_names], axis=0)
        cov_matrix = np.cov(stacked)
    else:
        cov_matrix = np.full((len(labels), len(labels)), np.nan)
    cov_matrix_out = {"labels": labels, "matrix": cov_matrix}

    # Leave-one-block-out ESS: h_without_b = h + log q_b(u_b), i.e. the
    # bridge factor as if block b contributed no reference correction.
    leave_one_block_out_ess = {}
    leave_one_block_out_ess_fraction = {}
    for name in block_names:
        h_without_b = h + block_logs[name]
        ess_b = importance_ess(h_without_b)
        leave_one_block_out_ess[name] = ess_b
        leave_one_block_out_ess_fraction[name] = (ess_b / n) if n else 0.0

    # Per-block tail diagnostic (heuristic; see docstring): rows where block
    # b's own draw is in its own lowest decile.
    block_tail_pareto_k_hat = {}
    for name in block_names:
        log_qb = block_logs[name]
        if log_qb.size:
            threshold = np.quantile(log_qb, 0.1)
            tail_mask = log_qb <= threshold
        else:
            tail_mask = log_qb.astype(bool)
        block_tail_pareto_k_hat[name] = pareto_k_hat(h[tail_mask])

    # Block-swap ("virtual ESS with one block ideally corrected"), only for
    # caller-supplied alternatives.
    block_swap = {}
    if alternatives:
        block_arrays = reference.block_arrays(draws)
        for name, alt_density in alternatives.items():
            if name not in block_logs:
                raise ValueError(
                    f"alternatives key {name!r} does not match any block name "
                    f"in {block_names}"
                )
            log_qb_alt = np.asarray(alt_density.log_prob(block_arrays[name]), dtype=float)
            h_alt = h + block_logs[name] - log_qb_alt
            finite_alt = np.isfinite(h_alt)
            var_alt = _safe_var(h_alt[finite_alt])
            ess_alt = importance_ess(h_alt)
            block_swap[name] = {
                "finite_fraction": float(finite_alt.mean()) if n else 0.0,
                "var": var_alt,
                "var_delta": var_alt - h_summary["var"],
                "ess": ess_alt,
                "ess_fraction": (ess_alt / n) if n else 0.0,
                "pareto_k_hat": pareto_k_hat(h_alt),
            }

    return {
        "n": n,
        "n_rejected": n_rejected,
        "block_names": block_names,
        "h": h_summary,
        "block_variance": block_variance,
        "cov_matrix": cov_matrix_out,
        "leave_one_block_out_ess": leave_one_block_out_ess,
        "leave_one_block_out_ess_fraction": leave_one_block_out_ess_fraction,
        "block_tail_pareto_k_hat": block_tail_pareto_k_hat,
        "block_swap": block_swap,
    }
