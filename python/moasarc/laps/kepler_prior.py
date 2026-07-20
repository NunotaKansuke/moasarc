"""Closed-form PSK orbital-element prior reference block (P4-1).

``KeplerPriorBlock`` is a *conditional block* (the duck-typed protocol
documented in :mod:`moasarc.laps.structured`: ``dim``,
``sample_conditioned(y, rng)``, ``log_prob_conditioned(z, y)``) over the
non-``log_s`` PSK orbital DOF ``z = (h, k, cos_i, mean_longitude)``.

Unlike :func:`moasarc.laps.orbit.orbit_block` (Method A: fit a Student-t
mixture to gapmoe forward-simulation draws, because the scientific prior over
the *state-vector* elements has no closed form in sampling coordinates), the
PSK coordinates were chosen precisely so their prior IS closed-form and
already normalized:

    U_disk(h, k; e_max) x U(-1, 1)(cos_i) x U(-pi, pi)(mean_longitude)

-- a uniform density over the eccentricity-vector disk of radius
``sqrt(e_max)`` (since ``e = h**2 + k**2``), times independent uniforms on
``cos_i`` and ``mean_longitude``.  Because the *support itself* is exactly
the prior (no broader-than-prior cover needed the way ``orbit_block``'s
Method A needs one), no mixture and no cover component are used here -- this
block's density is simply 0 outside its own support and a single constant
inside it.

``a`` (and hence the ``log(a)`` Jacobian factor from the ``log_s -> a``
change of variables) never appears here: ``a`` is not one of this block's
coordinates.  That factor is counted exactly once elsewhere, on the
scientific-prior side that evaluates ``log_s`` itself (see
``moasarc.laps.psk``'s module docstring and
``.note/PSK-LAPS_implementation_checklist.md`` P2-3/P3-1's "single counting"
note) -- ``KeplerPriorBlock`` must never be handed a Jacobian responsibility
for a coordinate it doesn't own.

a_min/a_max bounds
------------------
Per ``.note/PSK_conventions.md`` section 4, ``a``-bounds are a *target-side*
concern (evaluated wherever the scientific prior consumes the decoded
physical values, giving ``-inf`` outside them) and are never mixed into a
*reference* density's normalization (guardrails section 3.4's "sample-time
reject" is explicitly forbidden). ``KeplerPriorBlock`` has no ``a`` bounds
and needs none: it only ever produces finite (h, k, cos_i, mean_longitude),
which are always defined (``e < 1`` is guaranteed by ``e_max < 1``).

Canonical-branch note
----------------------
This block samples the *full* ``mean_longitude`` range ``(-pi, pi)``, not
the ``.note/PSK_conventions.md`` section 4bis canonical half-range
(``cos(mean_longitude) >= 0``). The two z-reflection branches
``(h, k, lambda)`` and ``(-h, -k, lambda + pi)`` are physically distinct
orbits (different ``Omega, omega``) that happen to produce identical
photometry; ``KeplerPriorBlock`` is the prior over the full physical orbital
DOF, so both branches carry their genuine, equal prior mass. The
canonical-branch halving (section 4bis) is a separate, narrower device for
contexts that must not double-count mirror orbits against light-curve-only
observables; nothing here performs that reduction.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["KeplerPriorBlock"]


class KeplerPriorBlock:
    """Normalized, closed-form reference prior over ``(h, k, cos_i, mean_longitude)``.

    Ignores ``y`` entirely (this factor of the scientific prior does not
    depend on the light-curve/galactic block) -- it only accepts and echoes
    ``y``'s row count so it satisfies the conditional-block protocol and can
    sit inside a :class:`~moasarc.laps.structured.StructuredReference`
    alongside blocks that *do* depend on ``y``. Deliberately has no
    ``dim_y`` attribute: unlike a genuine conditional, its component is
    compatible with any ``y``-block width.
    """

    dim = 4

    def __init__(self, e_max: float = 0.95):
        if not 0.0 < e_max < 1.0:
            raise ValueError(f"e_max must be in (0, 1), got {e_max!r}")
        self.e_max = float(e_max)
        # log(1 / (pi * e_max)) + log(1/2) + log(1/(2*pi)):
        # U_disk(h,k;e_max) x U(-1,1)(cos_i) x U(-pi,pi)(mean_longitude).
        self._log_norm = -(
            math.log(math.pi) + math.log(self.e_max) + math.log(2.0) + math.log(2.0 * math.pi)
        )

    def sample_conditioned(self, y, rng=None):
        y = np.atleast_2d(np.asarray(y, dtype=float))
        n = y.shape[0]
        generator = np.random.default_rng(rng)

        # Uniform draw on the (h, k) disk of radius sqrt(e_max) via the
        # sqrt(u) method (not rejection): angle uniform, radius = R*sqrt(u).
        phi = generator.uniform(0.0, 2.0 * math.pi, n)
        radius = np.sqrt(self.e_max * generator.uniform(0.0, 1.0, n))
        h = radius * np.cos(phi)
        k = radius * np.sin(phi)

        cos_i = generator.uniform(-1.0, 1.0, n)
        mean_longitude = generator.uniform(-math.pi, math.pi, n)

        return np.stack([h, k, cos_i, mean_longitude], axis=1)

    def log_prob_conditioned(self, z, y):
        z = np.atleast_2d(np.asarray(z, dtype=float))
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if z.shape[0] != y.shape[0]:
            raise ValueError(
                f"z and y must have the same number of rows: {z.shape[0]} != {y.shape[0]}"
            )
        if z.shape[1] != self.dim:
            raise ValueError(f"z has {z.shape[1]} columns but conditional dim is {self.dim}")

        h, k, cos_i, mean_longitude = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        e = h * h + k * k
        valid = (
            (e <= self.e_max)
            & (cos_i >= -1.0)
            & (cos_i <= 1.0)
            & (mean_longitude >= -math.pi)
            & (mean_longitude <= math.pi)
        )
        return np.where(valid, self._log_norm, -np.inf)
