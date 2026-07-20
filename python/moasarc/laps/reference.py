"""Fixed multiscale Student-t mixture reference density q0 (plan 3.2-3.4).

Pure numpy/scipy: no dependency on moasarc.Model or pocomc, so this can be
reused independently of any particular sampling backend.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_t

from ..priors import LogUniform, Uniform


class StudentTMixture:
    """Multiscale Student-t mixture, all components centered at ``center``.

    Component ``k`` has diagonal scale ``base_scale * scales[k]``. A mandatory
    cover component with its own (larger) diagonal scale and weight
    ``cover_weight`` is always appended, guaranteeing ``q0(u) > 0`` wherever
    the target has support (plan 2.4, 3.4). ``cover_weight`` is not a derived
    quantity -- it is a tunable, benchmarkable constructor argument.
    """

    def __init__(
        self,
        center,
        scales=(1.0, 3.0, 10.0),
        weights=None,
        *,
        df=5.0,
        base_scale=None,
        cover_scale=None,
        cover_weight=0.05,
    ):
        center = np.asarray(center, dtype=float).reshape(-1)
        dim = center.shape[0]

        scales = np.asarray(scales, dtype=float).reshape(-1)
        if scales.size == 0:
            raise ValueError("scales must be a non-empty sequence")

        if weights is None:
            weights = np.full(scales.shape, 1.0 / scales.size)
        else:
            weights = np.asarray(weights, dtype=float).reshape(-1)
            if weights.shape != scales.shape:
                raise ValueError("weights must have the same length as scales")

        if not 0.0 < cover_weight < 1.0:
            raise ValueError("cover_weight must lie in (0, 1)")

        if base_scale is None:
            base_scale = np.ones(dim)
        else:
            base_scale = np.broadcast_to(np.asarray(base_scale, dtype=float), (dim,)).copy()

        if cover_scale is None:
            # A cover well outside the widest seed component (plan 3.4: "broad
            # Student-t mixture centered at the optimum" is one valid choice).
            cover_scale = base_scale * (10.0 * scales.max())
        else:
            cover_scale = np.broadcast_to(np.asarray(cover_scale, dtype=float), (dim,)).copy()

        self.dim = dim
        self.center = center
        self.df = float(df)

        seed_weights = weights / weights.sum() * (1.0 - cover_weight)
        self._weights = np.concatenate([seed_weights, [cover_weight]])
        self._diag_scales = [base_scale * s for s in scales] + [cover_scale]
        self._log_weights = np.log(self._weights)

    def log_prob(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        component_log_probs = np.stack(
            [
                log_weight + multivariate_t.logpdf(u, loc=self.center, shape=np.diag(diag_scale**2), df=self.df)
                for log_weight, diag_scale in zip(self._log_weights, self._diag_scales)
            ],
            axis=0,
        )
        return logsumexp(component_log_probs, axis=0)

    def sample(self, size, rng=None):
        generator = np.random.default_rng() if rng is None else rng
        size = int(size)
        component = generator.choice(len(self._weights), size=size, p=self._weights)
        out = np.empty((size, self.dim))
        for k, diag_scale in enumerate(self._diag_scales):
            mask = component == k
            n = int(mask.sum())
            if n == 0:
                continue
            z = generator.standard_normal(size=(n, self.dim))
            chi2 = generator.chisquare(self.df, size=n)
            out[mask] = self.center + diag_scale * z * np.sqrt(self.df / chi2)[:, None]
        return out

    @classmethod
    def from_samples(
        cls,
        samples,
        *,
        df=5.0,
        scales=(1.0, 3.0),
        sample_weights=None,
        cover_inflation=10.0,
        cover_weight=0.05,
    ):
        """Fit a multiscale :class:`StudentTMixture` to (weighted) samples.

        Intended for tier-P blocks (plan 5.1/H1): ``samples`` are draws from a
        conditional scientific prior (e.g. a Galactic-model distance draw),
        not an optimizer mode, so there is no single ``center`` to hand the
        main constructor -- it is estimated here by weighted moments, using
        the same Student-t moment convention as
        :func:`moasarc.laps.distillation.fit_weighted_student_t_mixture`:
        ``center`` is the weighted mean, and the per-dimension ``base_scale``
        is the weighted standard deviation about that center, corrected by
        ``sqrt((df-2)/df)`` for ``df > 2`` so a single Student-t component
        moment-matches the sample covariance.

        ``sample_weights`` (optional, normalized internally; uniform by
        default) lets ``samples`` come from an importance- or otherwise
        already-weighted draw. ``scales``/``cover_weight`` are passed straight
        through to the constructor (mixture weight over ``scales`` split
        evenly, per plan 3.4); ``cover_inflation`` sets the mandatory cover
        component's scale as ``cover_inflation * max(scales) * base_scale``,
        guaranteeing full support (plan 2.4's "support hole" failure mode).

        A degenerate (near-constant) input dimension is floored at
        ``max(1e-12, 1e-6 * base_scale.max())`` so it can never produce an
        exactly zero scale.
        """
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2:
            raise ValueError("samples must be a 2-D (n_samples, dim) array")
        n_samples, dim = samples.shape
        if n_samples < 2:
            raise ValueError("samples must contain at least 2 rows")
        if not np.all(np.isfinite(samples)):
            raise ValueError("samples must be finite")

        if sample_weights is None:
            weights = np.full(n_samples, 1.0 / n_samples)
        else:
            weights = np.asarray(sample_weights, dtype=float).reshape(-1)
            if weights.shape != (n_samples,):
                raise ValueError("sample_weights must have one entry per sample")
            if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
                raise ValueError("sample_weights must be finite and non-negative")
            total = weights.sum()
            if total <= 0.0:
                raise ValueError("sample_weights must not be all zero")
            weights = weights / total

        scales_arr = np.asarray(scales, dtype=float).reshape(-1)
        if scales_arr.size == 0:
            raise ValueError("scales must be a non-empty sequence")

        center = weights @ samples
        variance = weights @ np.square(samples - center)
        t_correction = (df - 2.0) / df if df > 2.0 else 1.0
        base_scale = np.sqrt(np.maximum(variance * t_correction, 0.0))
        floor = max(1.0e-12, 1.0e-6 * float(base_scale.max()))
        base_scale = np.maximum(base_scale, floor)

        cover_scale = cover_inflation * scales_arr.max() * base_scale

        return cls(
            center,
            scales=scales,
            df=df,
            base_scale=base_scale,
            cover_scale=cover_scale,
            cover_weight=cover_weight,
        )


class ProductReference:
    """``q0(u) = prod_b q_b(u[block_b])`` over a disjoint partition of coordinates.

    Each entry of ``blocks`` is ``(indices, density)``: ``indices`` is a
    sequence of integer coordinate positions in the full ``u`` vector and
    ``density`` is any object satisfying the ``ReferenceDensity`` duck type
    used throughout this module (``.dim`` / ``.sample(size, rng=None)`` /
    ``.log_prob(u_batch) -> (n,)``) -- a :class:`StudentTMixture`, another
    :class:`ProductReference`, or anything else with the same contract. This
    is the hybrid-parameterization mechanism of plan 5.1: tier-D coordinates
    get a mode-centered :class:`StudentTMixture`, tier-P coordinates get a
    :meth:`StudentTMixture.from_samples`-fitted (or otherwise duck-typed)
    prior block, and ``ProductReference`` composes them without touching
    :mod:`pocomc_adapter` (which only ever calls ``.dim``/``.sample``/
    ``.log_prob``).
    """

    def __init__(self, blocks, *, names=None):
        blocks = list(blocks)
        if not blocks:
            raise ValueError("blocks must be a non-empty sequence")

        index_arrays = []
        densities = []
        for indices, density in blocks:
            idx = np.asarray(indices, dtype=int).reshape(-1)
            if idx.size == 0:
                raise ValueError("each block must have at least one coordinate index")
            if int(density.dim) != idx.size:
                raise ValueError(
                    f"block density.dim={int(density.dim)} does not match "
                    f"len(indices)={idx.size} for indices={idx.tolist()}"
                )
            index_arrays.append(idx)
            densities.append(density)

        total_dim = sum(idx.size for idx in index_arrays)
        all_indices = np.concatenate(index_arrays)
        unique, counts = np.unique(all_indices, return_counts=True)
        duplicates = unique[counts > 1]
        expected = np.arange(total_dim)
        missing = np.setdiff1d(expected, unique)
        out_of_range = np.setdiff1d(unique, expected)
        if duplicates.size or missing.size or out_of_range.size:
            raise ValueError(
                f"blocks must exactly partition coordinates 0..{total_dim - 1} "
                f"with no gaps or overlaps: duplicated={duplicates.tolist()}, "
                f"missing={missing.tolist()}, out_of_range={out_of_range.tolist()}"
            )

        if names is None:
            names = [f"block{i}" for i in range(len(index_arrays))]
        else:
            names = list(names)
            if len(names) != len(index_arrays):
                raise ValueError(
                    f"names must have one entry per block: got {len(names)} names "
                    f"for {len(index_arrays)} blocks"
                )
            if len(set(names)) != len(names):
                raise ValueError(f"names must be unique, got {names}")

        self.dim = int(total_dim)
        self._blocks = list(zip(index_arrays, densities))
        self.block_names = list(names)

    def sample(self, size, rng=None):
        generator = np.random.default_rng(rng)
        size = int(size)
        out = np.empty((size, self.dim))
        for idx, density in self._blocks:
            out[:, idx] = density.sample(size, rng=generator)
        return out

    def log_prob(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        total = np.zeros(u.shape[0])
        for idx, density in self._blocks:
            total = total + np.asarray(density.log_prob(u[:, idx]), dtype=float)
        return total

    def block_arrays(self, u):
        """Return each block's own coordinate sub-array (an ``(n, len(idx))``
        array per block name), i.e. exactly the argument each block's
        ``density.log_prob``/``.sample`` sees. Used by
        :func:`moasarc.laps.diagnostics.bridge_block_diagnostics` to evaluate
        block-swap ``alternatives`` against the same draws.
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        return {name: u[:, idx] for name, (idx, _density) in zip(self.block_names, self._blocks)}

    def log_prob_blocks(self, u):
        """Per-block log-density contributions on a ``(n, dim)`` batch.

        Returns ``{name: (n,) array}`` for each block, in the same order
        used to accumulate :meth:`log_prob`. The values sum *exactly* to
        ``log_prob(u)`` (same terms, same accumulation order -- this is
        tested in ``tests/test_laps_block_diagnostics.py``).
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        return {
            name: np.asarray(density.log_prob(u[:, idx]), dtype=float)
            for name, (idx, density) in zip(self.block_names, self._blocks)
        }


def flux_conditional_block(
    model,
    theta,
    *,
    df=5.0,
    scales=(1.0, 3.0),
    widen=1.5,
    cover_inflation=10.0,
    cover_weight=0.05,
):
    """Fit a 1-D reference block for log(theta*) from the model's own
    flux-conditional pushforward at ``theta`` (typically the optimizer mode).

    This automates the hand-tuned x-block scale used before H2-2 landed
    (see the comment in ``tests/test_laps_theta_star_explicit.py``'s V1
    test): rather than guessing a ``base_scale`` for the explicit
    ``log(theta*)`` coordinate, draw it from the same flux-conditional
    Student-t machinery the ``theta_star`` likelihood term already computes
    (plan section 4, checklist H2-2), via the public
    :meth:`Model.theta_star_pushforward` hook (H2-1).

    ``model.theta_star_pushforward(theta)["log_theta_star"]`` already
    samples ``c(Fs) + sigma * z`` at the fused likelihood's per-dataset flux
    conditionals -- so it carries both the flux-conditional spread of the
    relation center ``c(Fs)`` (as ``Fs`` is redrawn from its conditional)
    and the relation's intrinsic scatter ``sigma``. Fitting a
    :class:`StudentTMixture` directly to these draws with
    :meth:`StudentTMixture.from_samples` therefore gives a reference block
    whose scale already reflects both sources of spread, with no manual
    tuning.

    This is a **reference constructor only** (guardrails section 2.2): the
    fitted block is a proposal for SMC/pocoMC, never an additional target
    factor. It must never be multiplied into ``model.log_prob``.

    ``widen``: the pushforward above is evaluated at a single anchor
    ``theta`` (e.g. the optimizer mode), but in the actual joint posterior
    the relation center ``c(Fs)`` moves as the light-curve parameters ``y``
    move (e.g. through flux-slope degeneracies that shift the fitted source
    flux, as in the V1 test's ``d log fs / d slope`` coupling). The *marginal*
    posterior of ``log(theta*)`` is therefore wider than this single
    anchored conditional. ``widen`` inflates the fitted scale by a constant
    factor to cover that anchor-vs-marginal gap; it is a tunable safety
    factor, not a value derived from the model, in the same spirit as this
    module's ``cover_weight``/``cover_inflation`` conventions (plan 2.4/3.4).
    Implementation: ``widen`` is applied by scaling the ``scales`` tuple (and
    hence, through it, the derived ``cover_scale``) passed to
    ``StudentTMixture.from_samples`` by ``widen`` before the single fit call,
    rather than fitting once and mutating a live ``StudentTMixture`` in
    place. This is exactly equivalent to fitting the unwidened block and then
    rebuilding it with ``base_scale * widen``: every component's diagonal
    scale is ``base_scale * scales[k]``, and ``cover_scale`` is
    ``cover_inflation * max(scales) * base_scale``, so multiplying every
    entry of ``scales`` by ``widen`` multiplies every resulting diagonal
    scale (including the cover component's) by ``widen``, leaving
    ``base_scale`` (i.e. the data-derived moments) itself untouched. Pass
    ``widen=1.0`` to disable inflation and use the raw fit.

    Parameters
    ----------
    model : moasarc.Model
        A model configured with ``model.theta_star(...)`` (either mode).
    theta : sequence
        Full parameter vector at which to evaluate the pushforward
        (typically the optimizer/DE mode).
    df, scales, cover_inflation, cover_weight :
        Forwarded to :meth:`StudentTMixture.from_samples`.
    widen : float
        Safety inflation factor for the fitted scale (see above). Must be
        positive.

    Returns
    -------
    StudentTMixture
        A fitted, 1-D reference block suitable as one entry of a
        :class:`ProductReference`.

    Raises
    ------
    ValueError
        If ``model`` has no ``theta_star`` term configured, if ``widen`` is
        not positive, or if the pushforward's ``log_theta_star`` draws (or
        their per-draw ``log_sigmas``) are not finite.
    """
    if not (widen > 0.0):
        raise ValueError("flux_conditional_block: widen must be positive")

    try:
        pushforward = model.theta_star_pushforward(theta)
    except RuntimeError as exc:
        if "requires model.theta_star" in str(exc):
            raise ValueError(
                "flux_conditional_block requires a model configured with "
                "model.theta_star(...)"
            ) from exc
        raise

    draws = np.asarray(pushforward["log_theta_star"], dtype=float).reshape(-1)
    log_sigmas = np.asarray(pushforward["log_sigmas"], dtype=float).reshape(-1)
    if draws.size < 2:
        raise ValueError(
            "flux_conditional_block requires at least 2 theta_star pushforward "
            "draws to fit a scale"
        )
    if not (np.all(np.isfinite(draws)) and np.all(np.isfinite(log_sigmas))):
        raise ValueError(
            "flux_conditional_block: theta_star pushforward draws are not finite"
        )

    scales_arr = np.asarray(scales, dtype=float).reshape(-1)
    widened_scales = tuple((widen * scales_arr).tolist())

    return StudentTMixture.from_samples(
        draws[:, None],
        df=df,
        scales=widened_scales,
        cover_inflation=cover_inflation,
        cover_weight=cover_weight,
    )


class IndependentPriorReference:
    """A model's own independent per-coordinate prior, replayed as a reference (P5-1).

    "Method A: standard pocoMC directly from the scientific prior" (plan
    section P5) needs a ``ReferencePrior``-duck-typed object whose
    ``log_prob`` is *exactly* the model's own prior-and-Jacobian term --
    i.e. no LAPS fitting/anchoring at all, the textbook pocoMC baseline. For
    a coordinate registered via ``model.param(name, prior)`` with no custom
    ``transform``, ``moasarc.model.Model``'s optimizer-space density is
    ``prior.log_prob(transform.inverse(u)) + transform.log_abs_det_jacobian(u)``
    (``Model._decode``); this class reconstructs that quantity directly from
    the same ``moasarc.priors.Prior`` objects the caller already registered,
    without touching any ``Model`` internals.

    Only :class:`~moasarc.priors.Uniform` and
    :class:`~moasarc.priors.LogUniform` are supported (both this module's
    and ``moasarc.priors``'): their *default* transforms are respectively
    identity and log, and in both cases the optimizer-space density is
    itself flat over a known interval --
    ``Uniform(lower, upper)`` in ``u``-space for a ``Uniform`` prior
    (identity transform, ``u == value``), and ``Uniform(log(lower),
    log(upper))`` in ``u``-space for a ``LogUniform`` prior (log transform:
    ``value = exp(u)``, and ``LogUniform.log_prob(value) +
    log|d(exp(u))/du| = -log(log(upper/lower)) - u + u`` is constant --
    exactly "sampled in log coordinates" being uniform in the sampled
    coordinate). This covers every prior type the P5 production models
    (``.note/PSK-LAPS_implementation_plan.md`` section P5) actually
    register; anything else (``Normal``, ``Flat``, or a non-default
    ``transform``) raises rather than silently mismatching the real model's
    optimizer-space density.

    Parameters
    ----------
    priors : mapping or sequence of (name, Prior)
        One entry per model coordinate, in the same order as
        ``model.param_names`` (only the order matters for ``sample``/
        ``log_prob``'s column layout -- names are for error messages only).
    """

    def __init__(self, priors):
        items = list(priors.items()) if hasattr(priors, "items") else list(priors)
        if not items:
            raise ValueError("IndependentPriorReference requires at least one prior")

        names = []
        lowers = []
        uppers = []
        for name, prior in items:
            if isinstance(prior, LogUniform):
                lower, upper = math.log(prior.lower), math.log(prior.upper)
            elif isinstance(prior, Uniform):
                lower, upper = prior.lower, prior.upper
            else:
                raise ValueError(
                    f"IndependentPriorReference: unsupported prior {prior!r} for "
                    f"coordinate {name!r} (only Uniform and LogUniform, with their "
                    "default transforms, are supported)"
                )
            names.append(str(name))
            lowers.append(float(lower))
            uppers.append(float(upper))

        self.dim = len(names)
        self.names = names
        self._lower = np.asarray(lowers, dtype=float)
        self._upper = np.asarray(uppers, dtype=float)
        self._log_prob_const = float(-np.sum(np.log(self._upper - self._lower)))

    def sample(self, size, rng=None):
        generator = np.random.default_rng(rng)
        size = int(size)
        return generator.uniform(self._lower, self._upper, size=(size, self.dim))

    def log_prob(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        inside = np.all((u >= self._lower) & (u <= self._upper), axis=1)
        return np.where(inside, self._log_prob_const, -np.inf)


__all__ = [
    "StudentTMixture",
    "ProductReference",
    "flux_conditional_block",
    "IndependentPriorReference",
]
