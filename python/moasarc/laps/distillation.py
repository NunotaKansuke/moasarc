"""Tempered proposal distillation for the LAPS-SMC reference (plan 3.3-3.6).

The pilot loop iteratively improves the reference/proposal ``q_k`` before the
production pocoMC run:

1. draw ``u_i ~ q_k`` and compute ``h_i = log gamma_star(u_i) - log q_k(u_i)``
   via ``Model.log_prob_batch`` (the *total* target, plan 4.2 -- never a
   component decomposition);
2. pick the training-tempering coefficient ``eta_k`` as the largest value with
   ``ESS(exp(eta_k h_i)) >= rho_train * N_pilot`` (plan 3.3), reusing
   :func:`moasarc.laps.ess.bisect_for_target_ess` -- the same machinery as the
   production ``lambda'`` search;
3. refit the Student-t mixture by weighted moments under the training weights
   ``w_i \\propto exp(eta_k h_i)`` (PMC/AMIS-style forward-KL move toward
   ``q_k^{1-eta} gamma_star^{eta}``);
4. mix in a mandatory cover component, ``q_{k+1} = (1-eps) q_fit + eps
   q_cover`` (plan 3.4), so the proposal can never collapse onto the pilot
   particles.

Design choices and deliberate simplifications
---------------------------------------------

*Weighted refit* (:func:`fit_weighted_student_t_mixture`).  The plan's 3.3
weighted maximum likelihood is approximated by a single weighted
moment-matching step that preserves :class:`StudentTMixture`'s "one shared
center, several scalar scale multipliers, mandatory cover" structure:

- the shared center moves to the training-weighted mean (it is allowed to
  leave the optimizer mode ``u_hat`` -- the plan's 3.3 describes genuine
  PMC-style adaptation, not alpha-reweighting of a frozen shape);
- the per-dimension ``base_scale`` is set from the training-weighted variance
  about the new center, corrected by ``(df-2)/df`` so a single Student-t
  component would moment-match that variance (exact weighted-t MLE would need
  an EM loop over latent gamma variables; skipped on purpose);
- the scalar scale multipliers of the incoming mixture are inherited
  unchanged -- they are a structural multiscale safeguard, not a fitted
  quantity.  The fitted ``base_scale`` is assigned to the *narrowest*
  multiplier, so the refit mixture is slightly wider than a pure moment match
  (conservative, mass-covering, in the forward-KL spirit);
- the mixture weights over the scale components take one soft-responsibility
  (EM-like M-step) update under the new center/scales, floored at 1e-3 so no
  component dies permanently.

*Collapse prevention*.  ``q_{k+1}`` is built directly through
``StudentTMixture(cover_weight=epsilon)``: the class itself *is* the
``(1-eps) q_fit + eps q_cover`` mixture.  ``q_cover`` is a fresh wide
component around the *new* center whose diagonal scale is the elementwise
maximum of the previous proposal's cover scale and ``10 x`` the widest newly
fitted component -- the cover can therefore never shrink across iterations.
``epsilon`` (default 0.05) is a tunable benchmark value per plan 3.4, not a
derived constant.

*Rejected draws*.  Points with ``model.log_prob_batch == -inf`` (guards,
out-of-support priors) get ``h_i = -inf`` and *exactly zero* training weight,
including in the degenerate ``eta_k = 0`` fallback where the SMC tempering
convention would otherwise give them unit weight.

*Stopping* (:func:`run_distillation`).  A deliberately simple heuristic per
plan 3.6/13: each iteration evaluates a **fresh held-out batch** under the
newly fitted proposal (never the batch that trained it) and tracks the
held-out ``lambda_1`` -- the largest production temperature reaching
``ESS >= rho_train * N`` -- again via ``bisect_for_target_ess``.  The loop
stops when the held-out ``lambda_1`` gain falls below ``min_lambda1_gain``,
when ``eta_k`` degenerates to (almost) zero, or at ``max_iterations``; the
proposal with the *best* held-out ``lambda_1`` seen so far is returned (early
stopping against reference overfit, plan 13).  Held-out ``lambda_1`` is a
Monte Carlo estimate, so small-gain stops can trigger a little early; that is
acceptable because the best-so-far proposal is returned regardless.  The
plan's seed-robustness check (rerun with different seeds and compare ``h``
distributions) is *not* implemented here -- it would multiply the pilot
likelihood budget and belongs in a benchmark harness.

*Pareto k-hat*.  ``moasarc.laps.diagnostics`` did not exist when this module
was written, so a minimal private PSIS k-hat (:func:`_pareto_khat`, Zhang &
Stephens fit as in Vehtari et al. 2024) is inlined for the held-out tail
diagnostic.  Reconcile with ``moasarc.laps.diagnostics`` once both land.

*Freeze semantics* (plan 2.4).  The reference returned by
:func:`run_distillation` must be treated as **frozen**: production particles
must be redrawn fresh from it (e.g. by handing it to
``moasarc.laps.pocomc_adapter.run_laps_smc``), never recycled from the pilot
batches used here.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_t

from .ess import bisect_for_target_ess, importance_ess
from .reference import StudentTMixture

__all__ = ["distill_step", "run_distillation", "fit_weighted_student_t_mixture"]

# Mixture-weight floor in the responsibility update: keeps every scale
# component alive so the multiscale structure cannot silently degenerate to a
# single component. Tunable, not theoretically derived.
_COMPONENT_WEIGHT_FLOOR = 1.0e-3


# ---------------------------------------------------------------------------
# Minimal PSIS Pareto k-hat (private; see module docstring re: reconciliation
# with moasarc.laps.diagnostics).
# ---------------------------------------------------------------------------

def _gpd_khat(exceedances):
    """Zhang & Stephens (2009) posterior-mean shape fit for sorted GPD data."""
    y = np.asarray(exceedances, dtype=float)
    n = y.size
    quartile = y[int(n / 4.0 + 0.5) - 1]
    m = 30 + int(np.floor(np.sqrt(n)))
    j = np.arange(1.0, m + 1.0)
    b = 1.0 / y[-1] + (1.0 - np.sqrt(m / (j - 0.5))) / (3.0 * quartile)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = -np.mean(np.log1p(-b[:, None] * y[None, :]), axis=1)
        log_lik = n * (np.log(b / k) + k - 1.0)
    log_lik = np.where(np.isfinite(log_lik), log_lik, -np.inf)
    if not np.any(np.isfinite(log_lik)):
        return float("nan")
    weights = np.exp(log_lik - logsumexp(log_lik))
    b_post = float(np.sum(weights * b))
    khat = float(-np.mean(np.log1p(-b_post * y)))
    # Small-sample regularization toward 0.5 (Vehtari et al. 2024, eq. 22).
    return (n * khat + 5.0) / (n + 10.0)


def _pareto_khat(log_weights, min_tail=5):
    """Pareto k-hat of the importance weights ``exp(log_weights)``.

    Returns ``nan`` when there are too few finite weights to identify a tail
    (small pilot batches): the caller treats ``nan`` as "no tail diagnostic
    available", never as a pass or a fail.
    """
    lw = np.asarray(log_weights, dtype=float)
    lw = lw[np.isfinite(lw)]
    n = lw.size
    if n < 5 * min_tail:
        return float("nan")
    tail_len = int(np.ceil(min(0.2 * n, 3.0 * np.sqrt(n))))
    if tail_len < min_tail:
        return float("nan")
    lw_sorted = np.sort(lw)
    # Exceedances of the tail weights over the cutoff, on the max-normalized
    # weight scale so exp() cannot overflow.
    peak = lw_sorted[-1]
    cutoff = np.exp(lw_sorted[-tail_len - 1] - peak)
    exceedances = np.exp(lw_sorted[-tail_len:] - peak) - cutoff
    exceedances = np.sort(exceedances[exceedances > 0.0])
    if exceedances.size < min_tail:
        return float("nan")
    return _gpd_khat(exceedances)


# ---------------------------------------------------------------------------
# Weighted refit
# ---------------------------------------------------------------------------

def fit_weighted_student_t_mixture(samples, weights, template, *, cover_weight):
    """Weighted moment refit of a :class:`StudentTMixture` (see module docs).

    ``samples`` is ``(n, dim)``; ``weights`` are normalized training weights
    (zero entries -- e.g. guard-rejected draws -- contribute nothing);
    ``template`` supplies ``df``, the scale-multiplier structure and the
    previous cover scale; ``cover_weight`` is the collapse-prevention
    ``epsilon`` of plan 3.4.
    """
    samples = np.asarray(samples, dtype=float)
    weights = np.asarray(weights, dtype=float)
    df = template.df

    seed_diags = template._diag_scales[:-1]
    previous_cover = template._diag_scales[-1]
    previous_seed_weights = template._weights[:-1]
    base_previous = seed_diags[0]
    # Scalar multiplier of each seed component relative to the first, as the
    # geometric mean across dimensions (exact for mixtures built by the
    # canonical constructor, where it is a true scalar ratio).
    multipliers = np.array(
        [float(np.exp(np.mean(np.log(diag / base_previous)))) for diag in seed_diags]
    )
    multipliers = multipliers / multipliers.min()

    center = weights @ samples
    variance = weights @ np.square(samples - center)
    # Student-t moment match: Cov = df/(df-2) * scale^2 for df > 2.
    t_correction = (df - 2.0) / df if df > 2.0 else 1.0
    scale_floor = 1.0e-6 * base_previous
    base_scale = np.sqrt(np.maximum(variance * t_correction, np.square(scale_floor)))

    # One soft-responsibility step for the seed mixture weights under the new
    # center/scales (EM-like M-step for the weights only).
    component_log_pdf = np.stack(
        [
            multivariate_t.logpdf(
                samples, loc=center, shape=np.diag(np.square(base_scale * m)), df=df
            )
            for m in multipliers
        ],
        axis=0,
    )
    log_prior_weights = np.log(previous_seed_weights / previous_seed_weights.sum())
    log_responsibility = log_prior_weights[:, None] + component_log_pdf
    log_responsibility -= logsumexp(log_responsibility, axis=0, keepdims=True)
    new_weights = np.exp(log_responsibility) @ weights
    new_weights = np.maximum(new_weights, _COMPONENT_WEIGHT_FLOOR)
    new_weights /= new_weights.sum()

    # Fresh wide cover at the new center; never narrower than before.
    cover_scale = np.maximum(previous_cover, 10.0 * multipliers.max() * base_scale)

    return StudentTMixture(
        center,
        scales=multipliers,
        weights=new_weights,
        df=df,
        base_scale=base_scale,
        cover_scale=cover_scale,
        cover_weight=cover_weight,
    )


# ---------------------------------------------------------------------------
# One pilot iteration
# ---------------------------------------------------------------------------

def _pilot_h(model, proposal, n, rng):
    """Draw ``n`` pilot points and return ``(u, h)`` with ``h = -inf`` on
    model-rejected draws (never ``nan``)."""
    u = np.asarray(proposal.sample(int(n), rng=rng), dtype=float)
    log_target = np.asarray(model.log_prob_batch(u), dtype=float)
    log_proposal = np.asarray(proposal.log_prob(u), dtype=float)
    with np.errstate(invalid="ignore"):
        h = np.where(np.isfinite(log_target), log_target - log_proposal, -np.inf)
    return u, h


def distill_step(model, proposal, *, n_pilot, rho_train=0.5, epsilon=0.05, rng=None):
    """One tempered-distillation iteration (plan 3.3 + 3.4).

    Returns ``(new_proposal, diagnostics)`` where ``new_proposal`` is a fresh
    :class:`StudentTMixture` (already including the ``epsilon`` cover mix) and
    ``diagnostics`` reports ``eta``, the achieved training ESS, rejection
    counts, ``h`` statistics and a Pareto k-hat of the direct weights.

    Edge cases: if the training-ESS target is already met at ``eta = 1``
    (near-constant ``h``), ``eta = 1`` is used directly; if even infinitesimal
    tempering breaks the target (e.g. mass rejection), ``eta = 0`` falls back
    to uniform weights over the *accepted* draws only.
    """
    if not 0.0 < rho_train <= 1.0:
        raise ValueError("rho_train must lie in (0, 1]")
    n_pilot = int(n_pilot)
    if n_pilot < 2:
        raise ValueError("n_pilot must be at least 2")
    rng = np.random.default_rng(rng)

    u, h = _pilot_h(model, proposal, n_pilot, rng)
    finite = np.isfinite(h)
    if not np.any(finite):
        raise RuntimeError(
            "all pilot draws were rejected by the model; the proposal does not "
            "overlap the target support (check the reference center/scales)"
        )

    target_ess = rho_train * n_pilot
    # Largest eta in [0, 1] keeping ESS(exp(eta*h)) >= target (plan 3.3);
    # bisect_for_target_ess returns 1.0 when even the full step keeps the ESS
    # and ~0.0 when no positive eta can (both handled below).
    eta = bisect_for_target_ess(h, target_ess)

    log_train = np.full(n_pilot, -np.inf)
    log_train[finite] = eta * h[finite]
    train_weights = np.exp(log_train - logsumexp(log_train))

    fitted = fit_weighted_student_t_mixture(
        u, train_weights, proposal, cover_weight=epsilon
    )

    h_finite = h[finite]
    diagnostics = {
        "eta": float(eta),
        "target_train_ess": float(target_ess),
        "train_ess": importance_ess(log_train),
        "max_train_weight": float(train_weights.max()),
        "n_pilot": n_pilot,
        "n_rejected": int(n_pilot - finite.sum()),
        "h_mean": float(h_finite.mean()),
        "h_var": float(h_finite.var()),
        "h_max": float(h_finite.max()),
        "pareto_khat": _pareto_khat(h),
        "center_shift": float(np.linalg.norm(fitted.center - proposal.center)),
    }
    return fitted, diagnostics


# ---------------------------------------------------------------------------
# Pilot-loop driver
# ---------------------------------------------------------------------------

def _validate(model, proposal, n_holdout, rho, rng):
    """Held-out diagnostics of ``proposal`` on a fresh batch (plan 3.6)."""
    _, h = _pilot_h(model, proposal, n_holdout, rng)
    finite = np.isfinite(h)
    n_rejected = int(h.size - finite.sum())
    if not np.any(finite):
        return {
            "lambda1": 0.0,
            "ess_direct": 0.0,
            "max_direct_weight": float("nan"),
            "pareto_khat": float("nan"),
            "h_var": float("nan"),
            "n_rejected": n_rejected,
        }
    lambda1 = bisect_for_target_ess(h, rho * h.size)
    direct = np.where(finite, h, -np.inf)
    normalized = np.exp(direct - logsumexp(direct))
    return {
        "lambda1": float(lambda1),
        "ess_direct": importance_ess(direct),
        "max_direct_weight": float(normalized.max()),
        "pareto_khat": _pareto_khat(h),
        "h_var": float(h[finite].var()),
        "n_rejected": n_rejected,
    }


def run_distillation(
    model,
    initial_reference,
    *,
    max_iterations=4,
    n_pilot=512,
    rho_train=0.5,
    held_out_fraction=0.2,
    epsilon=0.05,
    min_lambda1_gain=0.02,
    min_eta=1.0e-3,
    seed=None,
):
    """Run the pilot distillation loop and return ``(final_reference, history)``.

    ``final_reference`` is the proposal with the best held-out ``lambda_1``
    seen during the loop (early stopping, plan 13) and must be treated as
    **frozen**: draw fresh production particles from it, e.g. via
    ``moasarc.laps.pocomc_adapter.run_laps_smc`` -- never reuse pilot draws
    (plan 2.4).

    ``history`` is one dict per evaluated proposal: iteration 0 records the
    held-out diagnostics of ``initial_reference``; each later entry carries
    the ``train_*`` diagnostics of the :func:`distill_step` that produced the
    proposal and the ``val_*`` held-out diagnostics evaluated on a fresh
    batch afterwards.  The last entry additionally records ``stop_reason``
    (``"lambda1_plateau"``, ``"degenerate_eta"`` or ``"max_iterations"``) and
    ``best_iteration``.

    ``min_lambda1_gain``/``min_eta``/``epsilon`` are tunable heuristics, not
    derived constants (plan 3.4/3.6).
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    if not 0.0 < held_out_fraction < 1.0:
        raise ValueError("held_out_fraction must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    n_holdout = max(int(round(held_out_fraction * n_pilot)), 16)

    current = initial_reference
    current_val = _validate(model, current, n_holdout, rho_train, rng)
    history = [
        {"iteration": 0, **{f"val_{key}": value for key, value in current_val.items()}}
    ]
    best_proposal = current
    best_lambda1 = current_val["lambda1"]
    best_iteration = 0
    stop_reason = "max_iterations"

    for iteration in range(1, int(max_iterations) + 1):
        fitted, train = distill_step(
            model,
            current,
            n_pilot=n_pilot,
            rho_train=rho_train,
            epsilon=epsilon,
            rng=rng,
        )
        # Held-out check on a fresh batch under the *new* proposal -- never
        # the batch that trained it (plan 3.6 / 13 train-validation split).
        new_val = _validate(model, fitted, n_holdout, rho_train, rng)
        history.append(
            {
                "iteration": iteration,
                **{f"train_{key}": value for key, value in train.items()},
                **{f"val_{key}": value for key, value in new_val.items()},
            }
        )
        if new_val["lambda1"] > best_lambda1:
            best_proposal = fitted
            best_lambda1 = new_val["lambda1"]
            best_iteration = iteration

        gain = new_val["lambda1"] - current_val["lambda1"]
        current, current_val = fitted, new_val

        if train["eta"] <= min_eta:
            # ESS collapses under any tempering: the fit is running on
            # (nearly) uniform weights and further iterations are noise.
            stop_reason = "degenerate_eta"
            break
        if gain < min_lambda1_gain:
            # Diminishing returns on held-out lambda_1 (plan 3.6). The
            # estimate is Monte Carlo noisy, but stopping slightly early is
            # safe because the best-so-far proposal is returned.
            stop_reason = "lambda1_plateau"
            break

    history[-1]["stop_reason"] = stop_reason
    history[-1]["best_iteration"] = best_iteration
    return best_proposal, history
