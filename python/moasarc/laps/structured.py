"""Conditional reference API: ``q0(y, z) = q_LC(y) * r(z|y)`` (H3 Step 1).

Guardrails (``.note/LAPS-SMC_H3plus_agent_guardrails.md`` section 3): the
independent :class:`~moasarc.laps.reference.ProductReference` can only express
``q_LC(y) * r(z)``.  H3's orbital block needs a *conditional* factor
``r(z|y)``, so this module adds a structured reference without touching the
existing H1/H2 fixed-anchor machinery.  Everything here is still just a
reference/proposal density -- it never enters the exact target (guardrails
section 1.1).

Conditional-block protocol
--------------------------

A *conditional block* is any object (duck-typed, like the ``ReferenceDensity``
protocol in :mod:`moasarc.laps.reference` -- no ABC) with:

- ``dim`` (int): the dimension of ``z``.
- ``sample_conditioned(y, rng=None) -> (n, dim)``: ``y`` is the ``(n, dim_y)``
  batch of already-drawn ``y`` rows; the result is one conditional ``z`` draw
  per row.
- ``log_prob_conditioned(z, y) -> (n,)``: the *normalized* exact conditional
  log-density ``log r(z_i | y_i)``, evaluated at each row's **own** ``y_i``
  (guardrails 3.2: evaluating at a fixed ``y_hat`` while sampling at ``y`` is
  a critical bug), including all normalization constants (guardrails 3.3).
- optionally ``dim_y`` (int): if present, :class:`StructuredReference`
  cross-checks it against the layout's ``y`` width.

``sample_conditioned`` and ``log_prob_conditioned`` MUST describe the same
normalized conditional distribution for every ``y``.  For mixtures this means
the density is always the full ``logsumexp`` over components with the same
weights used for sampling -- never the selected component alone.

H3 Step 2 plugs a gapmoe conditional-orbit sampler into this protocol; the
two implementations below are the plan-2.4 fixed-anchor MVP and the
guardrails-4.3 anchor mixture.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

__all__ = [
    "BlockLayout",
    "FixedAnchorConditional",
    "AnchorMixtureConditional",
    "ProductConditional",
    "StructuredReference",
]


class BlockLayout:
    """Maps the ``y`` and ``z`` blocks onto columns of the full ``u`` vector.

    ``y_indices`` / ``z_indices`` are integer column positions in ``u``.
    Together they must exactly partition ``0..dim-1`` -- no overlaps, no gaps
    (the same partition invariant enforced by ``ProductReference``).
    """

    def __init__(self, y_indices, z_indices):
        y_idx = np.asarray(y_indices, dtype=int).reshape(-1)
        z_idx = np.asarray(z_indices, dtype=int).reshape(-1)
        if y_idx.size == 0 or z_idx.size == 0:
            raise ValueError("y_indices and z_indices must each have at least one index")

        dim = y_idx.size + z_idx.size
        all_indices = np.concatenate([y_idx, z_idx])
        unique, counts = np.unique(all_indices, return_counts=True)
        duplicates = unique[counts > 1]
        expected = np.arange(dim)
        missing = np.setdiff1d(expected, unique)
        out_of_range = np.setdiff1d(unique, expected)
        if duplicates.size or missing.size or out_of_range.size:
            raise ValueError(
                f"y_indices and z_indices must exactly partition coordinates "
                f"0..{dim - 1} with no gaps or overlaps: "
                f"duplicated={duplicates.tolist()}, missing={missing.tolist()}, "
                f"out_of_range={out_of_range.tolist()}"
            )

        self.dim = int(dim)
        self.dim_y = int(y_idx.size)
        self.dim_z = int(z_idx.size)
        self.y_indices = y_idx
        self.z_indices = z_idx

    def combine(self, y, z):
        """Scatter ``(n, dim_y)`` and ``(n, dim_z)`` blocks into ``(n, dim)``."""
        y = np.atleast_2d(np.asarray(y, dtype=float))
        z = np.atleast_2d(np.asarray(z, dtype=float))
        if y.shape[0] != z.shape[0]:
            raise ValueError(
                f"y and z must have the same number of rows: {y.shape[0]} != {z.shape[0]}"
            )
        if y.shape[1] != self.dim_y or z.shape[1] != self.dim_z:
            raise ValueError(
                f"expected y with {self.dim_y} and z with {self.dim_z} columns, "
                f"got {y.shape[1]} and {z.shape[1]}"
            )
        out = np.empty((y.shape[0], self.dim))
        out[:, self.y_indices] = y
        out[:, self.z_indices] = z
        return out

    def split(self, u):
        """Gather the ``y`` and ``z`` blocks from a ``(n, dim)`` batch."""
        u = np.atleast_2d(np.asarray(u, dtype=float))
        if u.shape[1] != self.dim:
            raise ValueError(f"expected u with {self.dim} columns, got {u.shape[1]}")
        return u[:, self.y_indices], u[:, self.z_indices]


class FixedAnchorConditional:
    """The degenerate conditional ``r(z|y) = r(z|y_hat)`` (plan 2.4 MVP).

    Wraps any unconditional ``ReferenceDensity`` (e.g. a
    ``StudentTMixture.from_samples`` fit of conditional-prior draws taken at
    the mode ``y_hat``) as a conditional block that ignores ``y``.  With this
    block, :class:`StructuredReference` reproduces the H1/H2
    ``ProductReference`` results exactly: it sums the identical block
    log-densities and consumes the shared ``rng`` in the identical order.
    """

    def __init__(self, density):
        self.density = density
        self.dim = int(density.dim)

    def sample_conditioned(self, y, rng=None):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        return self.density.sample(y.shape[0], rng=rng)

    def log_prob_conditioned(self, z, y):
        z = np.atleast_2d(np.asarray(z, dtype=float))
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if z.shape[0] != y.shape[0]:
            raise ValueError(
                f"z and y must have the same number of rows: {z.shape[0]} != {y.shape[0]}"
            )
        if z.shape[1] != self.dim:
            raise ValueError(f"z has {z.shape[1]} columns but conditional dim is {self.dim}")
        return np.asarray(self.density.log_prob(z), dtype=float)


class AnchorMixtureConditional:
    """Smooth anchor-mixture conditional ``r(z|y) = sum_a omega_a(y) r_a(z)``
    (guardrails 4.3's recommended next stage after the fixed anchor).

    ``anchors`` is a ``(n_anchors, dim_y)`` array of ``y``-space anchor
    locations (chosen on the ``q_LC`` footprint); ``densities`` is one
    unconditional ``ReferenceDensity`` per anchor, all with the same ``dim``
    (the conditional's ``z`` dimension).

    Weights are an RBF softmax: ``omega_a(y) = softmax_a(-0.5 *
    ||(y - y_a) / bandwidth||^2)``, with ``bandwidth`` a positive scalar or
    per-``y``-dimension length scale.  Since each ``r_a`` is normalized over
    ``z`` and the weights sum to one for every ``y``, ``r(z|y)`` is a
    normalized conditional density (guardrails 3.3).

    Sample/density consistency (guardrails 3.2): both paths call the single
    :meth:`log_weights` implementation.  ``sample_conditioned`` draws each
    row's anchor from ``omega(y_row)`` and then samples that anchor's density;
    ``log_prob_conditioned`` is always the full
    ``logsumexp_a(log omega_a(y) + log r_a(z))`` -- never a selected
    component's density alone.
    """

    def __init__(self, anchors, densities, *, bandwidth=1.0):
        anchors = np.asarray(anchors, dtype=float)
        if anchors.ndim != 2 or anchors.shape[0] == 0:
            raise ValueError("anchors must be a non-empty 2-D (n_anchors, dim_y) array")
        if not np.all(np.isfinite(anchors)):
            raise ValueError("anchors must be finite")

        densities = list(densities)
        if len(densities) != anchors.shape[0]:
            raise ValueError(
                f"need exactly one density per anchor: got {len(densities)} densities "
                f"for {anchors.shape[0]} anchors"
            )
        dims = sorted({int(density.dim) for density in densities})
        if len(dims) != 1:
            raise ValueError(f"all anchor densities must have the same dimension, got dims={dims}")

        bandwidth = np.broadcast_to(
            np.asarray(bandwidth, dtype=float), (anchors.shape[1],)
        ).copy()
        if not np.all(np.isfinite(bandwidth)) or np.any(bandwidth <= 0.0):
            raise ValueError("bandwidth must be finite and strictly positive")

        self.dim = dims[0]
        self.dim_y = int(anchors.shape[1])
        self.anchors = anchors
        self.densities = densities
        self.bandwidth = bandwidth

    def _check_y(self, y):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if y.shape[1] != self.dim_y:
            raise ValueError(f"y has {y.shape[1]} columns but anchor dim_y is {self.dim_y}")
        return y

    def log_weights(self, y):
        """``log omega_a(y)`` as an ``(n, n_anchors)`` array, normalized per row.

        The single source of anchor weights for *both* the sampling and the
        density path (guardrails 3.2: identical weights in both).
        """
        y = self._check_y(y)
        delta = (y[:, None, :] - self.anchors[None, :, :]) / self.bandwidth
        logits = -0.5 * np.sum(delta * delta, axis=2)
        return logits - logsumexp(logits, axis=1, keepdims=True)

    def sample_conditioned(self, y, rng=None):
        y = self._check_y(y)
        generator = np.random.default_rng(rng)
        weights = np.exp(self.log_weights(y))
        # Per-row inverse-CDF anchor draw from omega(y_row).
        uniforms = generator.random(y.shape[0])
        anchor = np.sum(uniforms[:, None] >= np.cumsum(weights, axis=1), axis=1)
        anchor = np.minimum(anchor, len(self.densities) - 1)  # fp roundoff guard
        out = np.empty((y.shape[0], self.dim))
        for a, density in enumerate(self.densities):
            mask = anchor == a
            n = int(mask.sum())
            if n:
                out[mask] = density.sample(n, rng=generator)
        return out

    def log_prob_conditioned(self, z, y):
        z = np.atleast_2d(np.asarray(z, dtype=float))
        y = self._check_y(y)
        if z.shape[0] != y.shape[0]:
            raise ValueError(
                f"z and y must have the same number of rows: {z.shape[0]} != {y.shape[0]}"
            )
        if z.shape[1] != self.dim:
            raise ValueError(f"z has {z.shape[1]} columns but conditional dim is {self.dim}")
        log_w = self.log_weights(y)  # (n, n_anchors)
        component_log_probs = np.stack(
            [np.asarray(density.log_prob(z), dtype=float) for density in self.densities],
            axis=1,
        )  # (n, n_anchors)
        return logsumexp(log_w + component_log_probs, axis=1)


class ProductConditional:
    """``r(z|y) = prod_b r_b(z[block_b]|y)`` over a disjoint partition of ``z``.

    Generalizes :class:`~moasarc.laps.reference.ProductReference` (which
    composes *unconditional* blocks) to a product of *conditional* blocks
    that all share the same outer ``y`` -- the composition
    :class:`StructuredReference` itself needs whenever the ``z``-side of
    ``q0(u) = q_LC(y) * r(z|y)`` is not a single conditional block but
    several independent-given-``y`` ones, e.g. ``q_Gal(g|y) * q_Kep(z)``
    (plan section 6.1's three-factor ``q0 = q_LC(y) q_Gal(g|y)
    q_Kep(h,k,c_i,lambda)``: nest this as the ``conditional`` of an outer
    :class:`StructuredReference` whose ``y`` is the light-curve block, with
    ``blocks=[(g_indices, q_gal), (kep_indices, q_kep)]`` here).

    Each entry of ``blocks`` is ``(indices, conditional)``: ``indices`` are
    integer positions within the *local* ``z`` vector this object owns (not
    the outer ``u``'s full coordinate numbering -- exactly like
    :class:`BlockLayout`'s ``z_indices`` are local to ``u``, these are local
    to this object's own ``z``), and ``conditional`` is any object
    satisfying this module's conditional-block protocol. Every sub-block
    receives the *same* outer ``y`` unchanged (guardrails 3.2): a sub-block
    that, like :class:`KeplerPriorBlock`, ignores ``y`` entirely simply does
    so on its own -- this object never special-cases that.
    """

    def __init__(self, blocks, *, names=None):
        blocks = list(blocks)
        if not blocks:
            raise ValueError("blocks must be a non-empty sequence")

        index_arrays = []
        conditionals = []
        dim_y_values = set()
        for indices, conditional in blocks:
            idx = np.asarray(indices, dtype=int).reshape(-1)
            if idx.size == 0:
                raise ValueError("each block must have at least one coordinate index")
            if int(conditional.dim) != idx.size:
                raise ValueError(
                    f"block conditional.dim={int(conditional.dim)} does not match "
                    f"len(indices)={idx.size} for indices={idx.tolist()}"
                )
            conditional_dim_y = getattr(conditional, "dim_y", None)
            if conditional_dim_y is not None:
                dim_y_values.add(int(conditional_dim_y))
            index_arrays.append(idx)
            conditionals.append(conditional)

        if len(dim_y_values) > 1:
            raise ValueError(
                f"blocks disagree on dim_y: {sorted(dim_y_values)}"
            )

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
        self.dim_y = next(iter(dim_y_values)) if len(dim_y_values) == 1 else None
        self._blocks = list(zip(index_arrays, conditionals))
        self.block_names = list(names)

    def sample_conditioned(self, y, rng=None):
        generator = np.random.default_rng(rng)
        y = np.atleast_2d(np.asarray(y, dtype=float))
        out = np.empty((y.shape[0], self.dim))
        for idx, conditional in self._blocks:
            out[:, idx] = conditional.sample_conditioned(y, rng=generator)
        return out

    def log_prob_conditioned(self, z, y):
        z = np.atleast_2d(np.asarray(z, dtype=float))
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if z.shape[0] != y.shape[0]:
            raise ValueError(
                f"z and y must have the same number of rows: {z.shape[0]} != {y.shape[0]}"
            )
        if z.shape[1] != self.dim:
            raise ValueError(f"z has {z.shape[1]} columns but conditional dim is {self.dim}")
        total = np.zeros(z.shape[0])
        for idx, conditional in self._blocks:
            total = total + np.asarray(
                conditional.log_prob_conditioned(z[:, idx], y), dtype=float
            )
        return total

    def block_arrays(self, z):
        """Each sub-block's own ``z`` sub-array, keyed like :meth:`log_prob_blocks`."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        return {
            name: z[:, idx] for name, (idx, _conditional) in zip(self.block_names, self._blocks)
        }

    def log_prob_blocks(self, z, y):
        """Per-block log-density contributions; sums exactly to :meth:`log_prob_conditioned`."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        y = np.atleast_2d(np.asarray(y, dtype=float))
        return {
            name: np.asarray(conditional.log_prob_conditioned(z[:, idx], y), dtype=float)
            for name, (idx, conditional) in zip(self.block_names, self._blocks)
        }


class StructuredReference:
    """``q0(y, z) = q_LC(y) * r(z|y)`` (guardrails 3.1).

    ``layout`` is a :class:`BlockLayout`; ``lc_reference`` is any
    ``ReferenceDensity`` (``.dim/.sample/.log_prob``) over the ``y`` block;
    ``conditional`` is any conditional block (see the module docstring's
    protocol) over the ``z`` block.

    The outer object satisfies the same ``ReferenceDensity`` duck type as
    ``StudentTMixture``/``ProductReference``, so ``pocomc_adapter``
    (``ReferencePrior``, ``build_bridge_factor``, ``run_laps_smc``) works
    unchanged.

    ``log_prob`` evaluates the conditional at each row's **own** ``y`` --
    exactly the density that ``sample`` draws from (guardrails 3.2) -- and is
    a normalized exact log-density whenever both factors are (guardrails 3.3).
    """

    def __init__(self, layout, lc_reference, conditional):
        if int(lc_reference.dim) != layout.dim_y:
            raise ValueError(
                f"lc_reference.dim={int(lc_reference.dim)} does not match "
                f"layout dim_y={layout.dim_y}"
            )
        if int(conditional.dim) != layout.dim_z:
            raise ValueError(
                f"conditional.dim={int(conditional.dim)} does not match "
                f"layout dim_z={layout.dim_z}"
            )
        conditional_dim_y = getattr(conditional, "dim_y", None)
        if conditional_dim_y is not None and int(conditional_dim_y) != layout.dim_y:
            raise ValueError(
                f"conditional.dim_y={int(conditional_dim_y)} does not match "
                f"layout dim_y={layout.dim_y}"
            )
        self.layout = layout
        self.lc_reference = lc_reference
        self.conditional = conditional
        self.dim = int(layout.dim)

    def sample(self, size, rng=None):
        generator = np.random.default_rng(rng)
        size = int(size)
        y = np.asarray(self.lc_reference.sample(size, rng=generator), dtype=float)
        z = np.asarray(self.conditional.sample_conditioned(y, rng=generator), dtype=float)
        return self.layout.combine(y, z)

    def log_prob(self, u):
        y, z = self.layout.split(u)
        return np.asarray(self.lc_reference.log_prob(y), dtype=float) + np.asarray(
            self.conditional.log_prob_conditioned(z, y), dtype=float
        )

    def block_arrays(self, u):
        """Return the raw ``y``/``z`` sub-arrays, keyed like :meth:`log_prob_blocks`.

        Used by :func:`moasarc.laps.diagnostics.bridge_block_diagnostics` to
        evaluate block-swap ``alternatives`` against the same draws. Note
        that ``"conditional"``'s natural density protocol is
        ``log_prob_conditioned(z, y)`` (conditioned on ``y``); an
        ``alternatives["conditional"]`` swap only has access to the ``z``
        sub-array here and is evaluated as an *unconditional*
        ``alt.log_prob(z)``, i.e. it approximates the conditional swap by an
        unconditional one. Document this when interpreting such a swap.
        """
        y, z = self.layout.split(u)
        return {"lc": y, "conditional": z}

    def log_prob_blocks(self, u):
        """Per-block log-density contributions: ``{"lc": ..., "conditional": ...}``.

        Values sum exactly to :meth:`log_prob` (same two terms, same
        accumulation).
        """
        y, z = self.layout.split(u)
        return {
            "lc": np.asarray(self.lc_reference.log_prob(y), dtype=float),
            "conditional": np.asarray(
                self.conditional.log_prob_conditioned(z, y), dtype=float
            ),
        }
