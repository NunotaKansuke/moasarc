"""Anchor-dependence measurement for fixed-anchor conditionals (H3 Step 3).

Guardrails (``.note/LAPS-SMC_H3plus_agent_guardrails.md``):

- section 2.1: H1's fixed anchor ``r(z|y) ~ r(z|y_hat)`` is MVP-acceptable,
  but the reference residual MUST be diagnosed.
- section 4.3: the exact 4-step procedure -- (1) pick multiple ``y`` points on
  ``q_LC``'s footprint, (2) generate conditional physical samples at each,
  (3) compare the fixed-anchor residual ``Delta(y, z) = log p_sci(y, z) -
  log r(z|y_hat)``, (4) if the residual depends systematically on ``y``, move
  to an anchor mixture. Conditional flows come only after the anchor mixture
  is *measured* to be insufficient -- nothing here builds one (section 10
  Step 3.4).

Residual definition (Method A form of section 4.3's ``Delta``)
--------------------------------------------------------------
For the orbit block (Method A, see :mod:`moasarc.laps.orbit`) the conditional
*sampler* is available but the conditional's exact density ``p_sci(z|y)`` is
not, so ``Delta(y, z)`` cannot be evaluated literally. The implementable form
used here needs only the sampler and per-anchor fitted references:

    delta_ab(z) = log r_a(z) - log r_b(z),   z ~ conditional draws at y_b,

where ``r_a`` is the reference fitted to conditional draws taken at anchor
``y_a``. In expectation this is

    E_b[delta_ab] = -KL(p(.|y_b) || r_a) + KL(p(.|y_b) || r_b),

i.e. exactly "how much worse anchor a's fitted reference describes the
conditional at ``y_b`` than ``y_b``'s own fit does" -- the second KL term is
pure self-fit error and is small whenever the reference family fits at all
(the diagonal ``delta_aa = 0`` by construction calibrates it). A cross
residual that grows systematically with the anchor separation ``|y_a - y_b|``
is precisely section 4.3's "residual depends systematically on y" signal, up
to the shared additive term ``log p_sci`` contributes to every anchor's
``Delta`` at the same ``(y, z)`` (a term that cancels from *differences*
between anchors, which is what the anchor-mixture decision needs).

Threshold heuristic (guardrails section 9: a 指針, not a theorem)
-----------------------------------------------------------------
``recommend_anchor_mixture`` fires when the largest off-diagonal
``|mean residual|`` exceeds ``threshold_nats`` (default ``3.0``). Rationale:
a mean residual of ``k`` nats between footprint anchors means the fixed
anchor's importance weights systematically drift by a factor ``~ e^k`` as
``y`` moves across ``q_LC``'s footprint; a few nats is where that drift
starts to visibly cost first-``lambda`` / ESS rather than being absorbed by
the SMC bridge for free. It is a tunable guideline -- benchmark it (Step 4),
do not treat it as a correctness bound.

Everything in this module builds or measures *reference* densities only; the
exact target is never touched (guardrails section 1.1).
"""

from __future__ import annotations

import numpy as np

from .structured import AnchorMixtureConditional

__all__ = ["measure_anchor_dependence", "build_anchor_mixture"]


def _validate_anchors(anchors, *, minimum):
    anchors = np.asarray(anchors, dtype=float)
    if anchors.ndim != 2 or anchors.shape[0] < minimum:
        raise ValueError(
            f"anchors must be a 2-D (m, dim_y) array with at least {minimum} "
            f"row(s), got shape {anchors.shape}"
        )
    if not np.all(np.isfinite(anchors)):
        raise ValueError("anchors must be finite")
    return anchors


def _draw_and_fit(anchors, conditional_sampler, reference_factory, n, generator):
    """Per anchor: conditional draws + a reference fitted to those draws."""
    draws_per_anchor = []
    densities = []
    dim_z = None
    for y_row in anchors:
        draws = np.asarray(conditional_sampler(y_row, int(n), generator), dtype=float)
        if draws.ndim == 1:  # lenient: a 1-D conditional returned as (n,)
            draws = draws[:, None]
        if draws.ndim != 2 or draws.shape[0] < 2:
            raise ValueError(
                "conditional_sampler must return a 2-D (n_draws, dim_z) array "
                f"with at least 2 rows, got shape {draws.shape} at anchor "
                f"{y_row.tolist()}"
            )
        if not np.all(np.isfinite(draws)):
            raise ValueError(
                f"conditional_sampler returned non-finite draws at anchor "
                f"{y_row.tolist()}"
            )
        if dim_z is None:
            dim_z = draws.shape[1]
        elif draws.shape[1] != dim_z:
            raise ValueError(
                "conditional_sampler returned inconsistent z dimensions "
                f"across anchors: {dim_z} != {draws.shape[1]}"
            )
        draws_per_anchor.append(draws)
        densities.append(reference_factory(y_row, draws))
    return draws_per_anchor, densities


def measure_anchor_dependence(
    *,
    anchors,
    conditional_sampler,
    reference_factory,
    n=1024,
    rng=None,
    threshold_nats=3.0,
):
    """Measure how much the fixed-anchor approximation ``r(z|y) ~ r(z|y_hat)``
    costs across a set of ``y`` anchors (guardrails 4.3 steps 1-3, Method A
    residual form -- see the module docstring for the exact definition and
    its relation to ``Delta(y, z)``).

    Parameters
    ----------
    anchors : (m, dim_y) array_like
        ``y`` anchor points, chosen by the caller from ``q_LC``'s footprint
        (guardrails 4.3 step 1). At least 2 rows (there is no off-diagonal
        residual to measure otherwise).
    conditional_sampler : callable(y_row, n, rng) -> (n_draws, dim_z)
        Draws conditional physical samples at one anchor (step 2). May
        return fewer than ``n`` rows (e.g. accept/reject samplers); the
        count actually used is recorded per anchor.
    reference_factory : callable(y_row, draws) -> ReferenceDensity
        Fits one reference (``.log_prob`` duck type) to one anchor's draws,
        e.g. ``lambda y, d: StudentTMixture.from_samples(d, ...)``.
    n : int
        Draw count requested per anchor.
    rng :
        Seed or ``numpy.random.Generator``; consumed sequentially across
        anchors in row order.
    threshold_nats : float
        Recommendation threshold on the largest off-diagonal ``|mean
        residual|`` (default 3.0; a guideline per guardrails section 9, not
        a theorem -- see module docstring).

    Returns
    -------
    dict
        - ``"anchors"``: the validated ``(m, dim_y)`` anchor array;
        - ``"n"``: the requested per-anchor draw count;
        - ``"cross_residual_mean"``: ``(m, m)`` array; entry ``[a, b]`` is
          the mean of ``log r_a(z) - log r_b(z)`` over the conditional draws
          generated at anchor ``b`` (row = evaluating reference, column =
          generating anchor; the diagonal is 0 by construction);
        - ``"cross_residual_q90"``: ``(m, m)`` array; entry ``[a, b]`` is
          the 0.9 quantile of ``|log r_a(z) - log r_b(z)|`` over the same
          draws (the magnitude tail, complementing the signed mean);
        - ``"max_offdiag_mean_residual"``: largest off-diagonal
          ``|cross_residual_mean|`` in nats;
        - ``"max_offdiag_pair"``: the ``(a, b)`` index pair achieving it;
        - ``"recommend_anchor_mixture"``: ``max_offdiag_mean_residual >
          threshold_nats`` (guardrails 4.3 step 4);
        - ``"threshold_nats"``: the threshold used;
        - ``"per_anchor"``: list of ``{"n_requested", "n_draws"}`` fit
          metadata dicts, one per anchor.
    """
    anchors = _validate_anchors(anchors, minimum=2)
    if not threshold_nats > 0.0:
        raise ValueError("threshold_nats must be positive")
    generator = np.random.default_rng(rng)

    draws_per_anchor, densities = _draw_and_fit(
        anchors, conditional_sampler, reference_factory, n, generator
    )

    m = anchors.shape[0]
    cross_residual_mean = np.zeros((m, m))
    cross_residual_q90 = np.zeros((m, m))
    for b in range(m):
        draws_b = draws_per_anchor[b]
        log_rb = np.asarray(densities[b].log_prob(draws_b), dtype=float)
        for a in range(m):
            if a == b:
                continue  # delta_bb = 0 identically: same reference, same draws
            log_ra = np.asarray(densities[a].log_prob(draws_b), dtype=float)
            residual = log_ra - log_rb
            cross_residual_mean[a, b] = float(np.mean(residual))
            cross_residual_q90[a, b] = float(np.quantile(np.abs(residual), 0.9))

    offdiag = ~np.eye(m, dtype=bool)
    magnitudes = np.where(offdiag, np.abs(cross_residual_mean), -np.inf)
    flat_argmax = int(np.argmax(magnitudes))
    max_pair = tuple(int(i) for i in np.unravel_index(flat_argmax, (m, m)))
    max_offdiag = float(magnitudes[max_pair])

    return {
        "anchors": anchors,
        "n": int(n),
        "cross_residual_mean": cross_residual_mean,
        "cross_residual_q90": cross_residual_q90,
        "max_offdiag_mean_residual": max_offdiag,
        "max_offdiag_pair": max_pair,
        "recommend_anchor_mixture": bool(max_offdiag > float(threshold_nats)),
        "threshold_nats": float(threshold_nats),
        "per_anchor": [
            {"n_requested": int(n), "n_draws": int(draws.shape[0])}
            for draws in draws_per_anchor
        ],
    }


def build_anchor_mixture(
    anchors,
    conditional_sampler,
    reference_factory,
    *,
    bandwidth,
    n=1024,
    rng=None,
):
    """One-call upgrade path from the fixed anchor to the guardrails-4.3
    anchor mixture ``r(z|y) = sum_a omega_a(y) r_a(z)``.

    Fits one reference per anchor (same ``conditional_sampler`` /
    ``reference_factory`` contract as :func:`measure_anchor_dependence`, so a
    caller who saw ``recommend_anchor_mixture=True`` can reuse the exact same
    callables) and assembles the existing
    :class:`~moasarc.laps.structured.AnchorMixtureConditional` with RBF
    softmax weights of the given ``bandwidth`` (scalar or per-``y``-dimension;
    validated by ``AnchorMixtureConditional``). No conditional flow anywhere:
    that stage comes only after the anchor mixture is measured to be
    insufficient (guardrails section 10 Step 3.4 / section 4.3).

    Returns
    -------
    AnchorMixtureConditional
        Ready to serve as the conditional block of a
        :class:`~moasarc.laps.structured.StructuredReference`.
    """
    anchors = _validate_anchors(anchors, minimum=1)
    generator = np.random.default_rng(rng)
    _draws, densities = _draw_and_fit(
        anchors, conditional_sampler, reference_factory, n, generator
    )
    return AnchorMixtureConditional(anchors, densities, bandwidth=bandwidth)
