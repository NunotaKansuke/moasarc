"""gapmoe-backed conditional orbit reference block (LAPS-SMC H3 Step 2).

:func:`orbit_block` consumes gapmoe's *private, proposal-construction-only*
conditional orbit-completion sampler
(``gapmoe.param_types._orbit_proposal.sample_orbit_completion``, gapmoe branch
``laps-orbit-proposal``) and fits a :class:`~moasarc.laps.reference.
StudentTMixture` to its draws.  The result is an unconditional reference
density over the non-fixed Kepler orbit DOF -- a subset of
``(g1, g2, g3, lom_szs, lom_ar)`` in ``BinaryKeplerParamType.names`` order --
suitable as the ``density`` of a
:class:`~moasarc.laps.structured.FixedAnchorConditional` inside a
:class:`~moasarc.laps.structured.StructuredReference`.

Method A (guardrails section 4.4)
---------------------------------
The sampler returns **samples and diagnostics only, never a proposal
log-density**.  The Student-t mixture fitted here to the draws (in the
``(g, lom)`` *sampling coordinates*) **is** the reference density: its own
``log_prob`` is used as ``log r(z | y_hat)``, and no element-space density or
coordinate-transform Jacobian is ever layered on top.  This makes Jacobian
double-counting between element and sampling coordinates impossible by
construction.  As always, the block is a reference/proposal only -- it never
enters the exact target (guardrails section 1.1).

Two-layer valid-support cover (guardrails section 3.4)
------------------------------------------------------
Naively inflating scales in the ``(g, lom)`` coordinates throws mass at
unbound/invalid orbits, so the cover is built in two layers following the
section-3.4 priority order:

1. **Priority 1 -- valid-support cover draws**: in addition to the ``n`` main
   draws, ``round(cover_fraction * n)`` extra draws are forward-simulated
   with a *widened element prior* (``cover_element_prior``; the documented
   default widens ``dl_frac`` to log-uniform on ``(0.005, 0.995)`` -- still
   strictly inside ``(0, 1)``, i.e. still on the physically allowed lens
   distance range ``0 < DL < DL_max`` -- and eccentricity to
   ``Uniform(0, 0.99)``).  These draws pass the *same* gapmoe validity
   predicate as the main draws, so they widen the fitted mixture's mass over
   the wider **valid** region rather than over invalid orbits.  They are
   included in the single ``StudentTMixture.from_samples`` fit with uniform
   per-draw ``sample_weights``, so they carry roughly
   ``cover_fraction / (1 + cover_fraction)`` of the fit mass.
2. **Last resort -- the mixture's own ``cover_inflation`` tail**: the fitted
   ``StudentTMixture`` always appends a broad Student-t cover component of
   weight ``cover_weight``.  This is exactly the "naive inflation" that
   section 3.4 ranks last, and it is kept only as a small-weight support
   backstop behind layer 1, guaranteeing ``q0 > 0`` everywhere.
"""

from __future__ import annotations

import numpy as np

from .reference import StudentTMixture

__all__ = ["orbit_block"]

# Documented default widening for the layer-1 valid-support cover draws.
# ``dl_frac`` must never leave (0, 1): it is DL as a fraction of the entire
# physically allowed range DL_max = 1/(thE*piE), so widening within (0, 1)
# stays on the valid-orbit support by construction.
_COVER_DL_FRAC_RANGE = (0.005, 0.995)
_COVER_E_RANGE = (0.0, 0.99)


def _default_cover_element_prior():
    """Widened element prior for the layer-1 cover draws (see module docs).

    Only the element draws whose defaults do not already span their full
    physical range are widened: ``dl_frac`` (default log-uniform on
    ``(0.02, 0.98)``) and ``e`` (default ``Uniform(0, 0.95)``).  The angular
    elements and ``cos_i`` already cover their full ranges by default.
    """
    lo, hi = np.log(_COVER_DL_FRAC_RANGE[0]), np.log(_COVER_DL_FRAC_RANGE[1])
    e_lo, e_hi = _COVER_E_RANGE
    return {
        "dl_frac": lambda rng, m: np.exp(rng.uniform(lo, hi, m)),
        "e": lambda rng, m: rng.uniform(e_lo, e_hi, m),
    }


def orbit_block(
    *,
    fixed,
    context,
    n=2048,
    element_prior=None,
    cover_fraction=0.1,
    cover_element_prior=None,
    df=5.0,
    scales=(1.0, 2.0),
    cover_weight=0.05,
    rng=None,
):
    """Fit a Student-t mixture reference block for the free orbit DOF from
    gapmoe's conditional orbit-completion proposal (Method A: the fit IS the
    reference density; no element-space density is ever added).

    Parameters
    ----------
    fixed : mapping
        Conditioning values forwarded to ``sample_orbit_completion``: all
        nine non-orbit components of ``BinaryKeplerParamType.names`` and,
        optionally, pinned orbit components.  Recorded verbatim in
        ``info["conditioned_on"]`` (guardrails 4.2: the ``y`` of
        ``r(z | y)`` is never left ambiguous).
    context : mapping
        ``{"thS": mas, "vEarth": (vN, vE)}``, exactly as the Kepler
        param_type requires.
    n : int
        Number of main draws requested from the sampler.
    element_prior : mapping, optional
        Element-prior overrides for the main draws (sampler keys:
        ``"e", "cos_i", "omega", "mean_anomaly", "dl_frac"``).
    cover_fraction : float
        The layer-1 cover draw budget as a fraction of ``n``
        (``round(cover_fraction * n)`` draws).  ``0`` disables layer 1.
    cover_element_prior : mapping, optional
        Element prior for the layer-1 cover draws.  Defaults to the
        documented widened prior (see module docstring).  It is passed to the
        sampler *instead of* ``element_prior`` (not merged with it), so the
        cover stays wide even when the main prior is narrowed.
    df, scales, cover_weight :
        Forwarded to :meth:`StudentTMixture.from_samples` (``cover_weight``
        sets the layer-2 backstop component's mixture weight).
    rng :
        ``numpy.random.Generator`` or seed; consumed sequentially by the main
        and then the cover sampler call.

    Returns
    -------
    (mixture, info)
        ``mixture`` is the fitted :class:`StudentTMixture` (the reference
        density itself, per Method A).  ``info`` is a plain dict with the
        guardrails-4.2/4.5 metadata: ``columns``, ``conditioned_on``,
        ``theta_names``, ``variant``, ``prior_spec`` /
        ``cover_prior_spec``, ``acceptance`` / ``cover_acceptance``,
        ``n_main`` / ``n_cover``, ``n_proposed`` / ``cover_n_proposed``,
        and the raw ``draws`` / ``cover_draws`` arrays (sampling
        coordinates) for support diagnostics.

    Raises
    ------
    ImportError
        If the installed gapmoe does not provide the sampler.
    RuntimeError
        Propagated from the sampler when the conditioning admits no valid
        bound orbit (hostile pins).
    ValueError
        On invalid arguments or non-finite draws.
    """
    try:
        from gapmoe.param_types._orbit_proposal import sample_orbit_completion
    except ImportError as exc:
        raise ImportError(
            "orbit_block requires gapmoe's private conditional orbit-completion "
            "sampler (gapmoe.param_types._orbit_proposal.sample_orbit_completion), "
            "which is only available on the gapmoe 'laps-orbit-proposal' branch; "
            "the installed gapmoe does not provide it. Put that gapmoe checkout "
            "on PYTHONPATH ahead of the installed one."
        ) from exc

    n = int(n)
    if n < 2:
        raise ValueError("orbit_block: n must be at least 2")
    if not cover_fraction >= 0.0:
        raise ValueError("orbit_block: cover_fraction must be non-negative")

    generator = np.random.default_rng(rng)

    # Main draws: conditional forward simulation on the valid-orbit support.
    # A hostile `fixed` raises RuntimeError inside the sampler; propagate it.
    main = sample_orbit_completion(
        fixed=fixed, context=context, n=n, element_prior=element_prior,
        rng=generator,
    )

    # Layer-1 valid-support cover draws (guardrails 3.4 priority 1).
    n_cover_requested = int(round(cover_fraction * n))
    cover = None
    if n_cover_requested > 0:
        cover = sample_orbit_completion(
            fixed=fixed, context=context, n=n_cover_requested,
            element_prior=(
                _default_cover_element_prior()
                if cover_element_prior is None
                else cover_element_prior
            ),
            rng=generator,
        )
        if cover.columns != main.columns:  # pragma: no cover - defensive
            raise RuntimeError(
                "orbit_block: main and cover sampler calls returned different "
                f"columns: {main.columns} != {cover.columns}"
            )

    if not main.acceptance > 0.0:  # pragma: no cover - sampler raises first
        raise RuntimeError("orbit_block: main draw acceptance is not positive")

    parts = [main.draws]
    if cover is not None:
        parts.append(cover.draws)
    draws = np.concatenate(parts, axis=0)
    if draws.shape[0] < 2:
        raise ValueError(
            "orbit_block: fewer than 2 accepted draws; increase n or widen "
            "the element prior"
        )
    if not np.all(np.isfinite(draws)):
        raise ValueError("orbit_block: sampler returned non-finite draws")

    # Single fit over main + cover draws, uniform per-draw weights: the cover
    # draws extend the fitted mass over the wider *valid* region (layer 1),
    # while from_samples' mandatory cover_inflation tail stays as the layer-2
    # last-resort backstop.  Method A: this fit IS the reference density.
    sample_weights = np.ones(draws.shape[0])
    mixture = StudentTMixture.from_samples(
        draws,
        df=df,
        scales=scales,
        sample_weights=sample_weights,
        cover_weight=cover_weight,
    )

    info = {
        "columns": tuple(main.columns),
        "conditioned_on": dict(main.conditioned_on),
        "theta_names": tuple(main.theta_names),
        "variant": main.variant,
        "prior_spec": dict(main.prior_spec),
        "acceptance": float(main.acceptance),
        "n_main": int(main.draws.shape[0]),
        "n_proposed": int(main.n_proposed),
        "draws": main.draws,
        "cover_acceptance": (
            float(cover.acceptance) if cover is not None else None
        ),
        "n_cover": int(cover.draws.shape[0]) if cover is not None else 0,
        "cover_n_proposed": (
            int(cover.n_proposed) if cover is not None else 0
        ),
        "cover_draws": (
            cover.draws
            if cover is not None
            else np.empty((0, main.draws.shape[1]))
        ),
        "cover_prior_spec": (
            dict(cover.prior_spec) if cover is not None else None
        ),
    }
    return mixture, info
