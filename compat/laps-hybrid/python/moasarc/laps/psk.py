"""PSK (Projected-Separation Kepler) reparameterization wiring (P3-1).

Wires the 5 PSK sampling coordinates ``(log_s, h, k, cos_i, mean_longitude)``
into a ``model.reparam()`` block whose transform calls
``gapmoe.orbit.projected_kepler.forward`` and outputs the engine-facing
Kepler orbit names ``(g1, g2, g3, lom_szs, lom_ar)`` -- the field
correspondence fixed by ``.note/PSK_conventions.md`` (C8-C10): ``g1,g2,g3 =
gamma1,gamma2,gamma3`` (frame-T velocity components), ``lom_szs = rs``,
``lom_ar = a_s``.

This block deliberately never registers a ``log_jacobian``: the ``log(a)``
Jacobian factor from the ``log_s -> a`` change of variables is counted
exactly once, on the gapmoe/scientific-prior side (the planned P4
``KeplerPriorBlock``) -- see ``.note/PSK-LAPS_implementation_checklist.md``
P2-3 ("single counting") and ``.note/PSK-LAPS_implementation_plan.md``
section 5. Attaching a Jacobian here too would double-count it.

This is a *pure coordinate transform* like ``projected_kepler.forward``
itself: no scientific a-bounds or orbit-validity rejection are applied here
(``result.valid``/``result.consistency_error`` are not consulted) --
bounds/validity normalization is P4 prior-layer responsibility, matching the
P1/P2 pure-transform boundary.

The pre-existing state-vector path (``model.param()`` on the same 5 names
directly, alongside ``physics.Microlensing(orbital_motion="kepler")``) is
untouched by this module and remains the other side of the P3-1
feature-flag choice. A ``Model`` may use at most one of the two paths for
the same target names: attempting both raises ``ValueError`` from
``moasarc.Model.param()``/``.reparam()`` (see ``model.py``'s overlap
guards).
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Optional, Sequence, Union

__all__ = [
    "add_psk_orbit_block",
    "add_psk_orbital_prior",
    "add_psk_a_bounds_prior",
    "DEFAULT_PSK_TARGETS",
]

#: (g1, g2, g3, lom_szs, lom_ar), i.e. (gamma1, gamma2, gamma3, rs, a_s) in
#: OrbitalTransformResult -- the fixed 5-name/5-field correspondence.
DEFAULT_PSK_TARGETS = ("g1", "g2", "g3", "lom_szs", "lom_ar")

_PSK_LOCAL_NAMES = ("log_s", "h", "k", "cos_i", "mean_longitude")


def add_psk_orbit_block(
    model,
    *,
    context: Union[object, Callable[[Mapping[str, float]], object]],
    targets: Sequence[str] = DEFAULT_PSK_TARGETS,
    priors: Optional[Mapping[str, object]] = None,
    strict: bool = True,
    n_iter: int = 40,
    consistency_tol: Optional[float] = None,
    expose_a: Optional[str] = None,
    expose_hk: bool = False,
):
    """Register the PSK reparam block on ``model`` and return it.

    Parameters
    ----------
    model : moasarc.Model
    context : gapmoe.orbit.projected_kepler.OrbitalContext, or callable
        Either a fixed ``OrbitalContext`` (the common case: ``total_mass``
        and ``einstein_radius_physical`` known ahead of time), or a callable
        ``(local: Mapping[str, float]) -> OrbitalContext`` built from the
        block's own local sampled values -- used for the H1 explicit-DS
        passthrough pattern (P3-2), where an extra coordinate (e.g. ``DS``)
        is registered as both a block-local ``.param()`` and a declared
        target so its sampled value is visible here.
    targets : sequence of str
        The engine-facing names this block outputs. The first 5 must be, in
        order, the ``(g1, g2, g3, lom_szs, lom_ar)``-equivalent names (any
        renaming is allowed as long as the order matches
        ``DEFAULT_PSK_TARGETS``). Extra names beyond the first 5 are treated
        as identity-passthrough targets (P3-2 pattern): callers must also
        ``.param()`` those names as block-locals themselves (via the
        returned block) before the model is first evaluated.
    priors : mapping, optional
        Prior overrides for the 5 PSK coordinates, keyed by
        ``"log_s", "h", "k", "cos_i", "mean_longitude"``. Missing entries
        fall back to module defaults (``log_s: Uniform(-3, 3)``; ``h, k,
        cos_i: Uniform(-1, 1)``; ``mean_longitude: Uniform(-pi, pi)``).
    strict, n_iter, consistency_tol :
        Forwarded to ``projected_kepler.forward``.
    expose_a : str, optional
        If given, also output the semi-major axis ``result.a`` under this
        name (auto-appended to ``targets``; must not already be one of
        ``targets``). ``a`` is otherwise computed inside the transform and
        discarded -- not one of the 5 fixed orbit outputs and not a
        passthrough -- so callers that need a target-side ``a_min``/``a_max``
        cutoff (``.note/PSK_conventions.md`` section 4, section 11.1 option
        1: target-side only, never folded into a reference's normalization)
        must request it here; see :func:`add_psk_a_bounds_prior`. Defaults to
        ``None`` (unchanged behavior/target list) for backward compatibility.
    expose_hk : bool
        If true, also republish ``h`` and ``k`` as identity passthrough
        targets (auto-appended to ``targets``, like ``expose_a``): block-
        local reparam coordinates otherwise never appear in the ``values``
        dict any ``model.prior()`` term or ``model.theta_star_pushforward``
        sees (only top-level ``model.param()``s and this block's *targets*
        do), so a target-side ``model.prior()`` correction over ``(h, k)``
        such as :func:`add_psk_orbital_prior` needs this to read them by
        name. Defaults to ``False``: a real magnification engine's native
        parameter merge (e.g. ``lcbinint``'s ``orbital_motion="kepler"``
        mode) forwards every ``values`` entry to the engine and raises on
        any name it does not recognize, so this must stay off whenever a
        magnification engine consumes the same ``values`` dict -- only turn
        it on for engine-free / prior-only models (as
        :func:`add_psk_orbital_prior`'s own callers are).

    Returns
    -------
    moasarc.model.Reparameterization
        The created block (params + transform already set; no
        log_jacobian). Still mutable: P3-2 passthrough callers add further
        ``.param()``s to it before first evaluation.

    Raises
    ------
    ImportError
        If ``gapmoe.orbit.projected_kepler`` (gapmoe branch
        ``laps-orbit-proposal``) is not importable.
    """
    try:
        from gapmoe.orbit.projected_kepler import ProjectedKeplerState, forward
    except ImportError as exc:
        raise ImportError(
            "add_psk_orbit_block requires gapmoe.orbit.projected_kepler "
            "(gapmoe branch 'laps-orbit-proposal'); put that checkout on "
            "PYTHONPATH ahead of the installed gapmoe."
        ) from exc

    import moasarc

    targets = tuple(str(name) for name in targets)
    if len(targets) < 5:
        raise ValueError(
            "add_psk_orbit_block: targets must include at least the 5 "
            "PSK-mapped names (g1, g2, g3, lom_szs, lom_ar equivalents)"
        )
    orbit_targets, passthrough_targets = targets[:5], targets[5:]

    if expose_a is not None:
        expose_a = str(expose_a)
        if expose_a in targets:
            raise ValueError(
                f"add_psk_orbit_block: expose_a name {expose_a!r} is already "
                "one of targets"
            )
        targets = targets + (expose_a,)

    if expose_hk:
        _hk_passthrough = tuple(name for name in ("h", "k") if name not in targets)
        if _hk_passthrough:
            targets = targets + _hk_passthrough

    prior_overrides = dict(priors or {})
    defaults = {
        "log_s": moasarc.Uniform(-3.0, 3.0),
        "h": moasarc.Uniform(-1.0, 1.0),
        "k": moasarc.Uniform(-1.0, 1.0),
        "cos_i": moasarc.Uniform(-1.0, 1.0),
        "mean_longitude": moasarc.Uniform(-math.pi, math.pi),
    }

    block = model.reparam(targets)
    for name in _PSK_LOCAL_NAMES:
        block.param(name, prior_overrides.get(name, defaults[name]))

    context_fn = context if callable(context) else (lambda _local, _ctx=context: _ctx)

    @block.transform
    def _psk_transform(**local):
        state = ProjectedKeplerState(
            log_s=local["log_s"],
            projected_pa=0.0,
            h=local["h"],
            k=local["k"],
            cos_i=local["cos_i"],
            mean_longitude=local["mean_longitude"],
        )
        result = forward(
            state,
            context_fn(local),
            strict=strict,
            n_iter=n_iter,
            consistency_tol=consistency_tol,
        )
        out = {
            orbit_targets[0]: float(result.gamma1),
            orbit_targets[1]: float(result.gamma2),
            orbit_targets[2]: float(result.gamma3),
            orbit_targets[3]: float(result.rs),
            orbit_targets[4]: float(result.a_s),
        }
        for name in passthrough_targets:
            out[name] = local[name]
        if expose_a is not None:
            out[expose_a] = float(result.a)
        if expose_hk:
            for name in ("h", "k"):
                if name not in out:
                    out[name] = local[name]
        return out

    return block


def add_psk_orbital_prior(model, *, e_max: float = 0.95, priority: int = 10):
    """Register the target-side scientific prior over ``(h, k)`` (P4-1/P4-2).

    ``add_psk_orbit_block`` registers ``h`` and ``k`` with independent flat
    box priors (default ``Uniform(-1, 1)`` each) purely as *sampling bounds*
    -- ``moasarc.Model.param()`` only supports one independent marginal
    density per named coordinate, so it cannot express the true joint
    scientific prior directly: a uniform prior on eccentricity
    ``e in [0, e_max]`` (the design choice fixed by
    ``.note/PSK-LAPS_implementation_checklist.md`` P4-1's ``U_disk``) maps,
    via ``e = h**2 + k**2``, to a *uniform density over the (h, k) disk of
    radius sqrt(e_max)* -- not a product of two independent per-axis
    densities, and not the ``Uniform(-1, 1)^2`` box the two ``.param()``
    calls contribute on their own.

    This function adds the missing correction as one extra ``model.prior()``
    term: a constant shift from the box density to the disk density inside
    the disk, and ``-inf`` in the box's corners (``h**2 + k**2 > e_max``,
    which the box alone would otherwise assign nonzero mass). Combined with
    the two box terms already contributed by ``.param()``, the *total*
    target log-density over ``(h, k)`` becomes exactly
    ``moasarc.laps.kepler_prior.KeplerPriorBlock(e_max).log_prob_conditioned``'s
    ``(h, k)`` factor -- i.e. exactly the same closed-form density used as
    this block's LAPS-SMC reference (P4-2: the "z-direction is free"
    guardrails-6.3 property, since target and reference agree exactly here).

    ``cos_i`` and ``mean_longitude`` need no correction: their default
    ``Uniform(-1, 1)`` / ``Uniform(-pi, pi)`` box priors already exactly
    equal ``KeplerPriorBlock``'s own factors for those two coordinates.

    Preconditions (not cross-validated here): ``h`` and ``k`` must still
    carry their ``add_psk_orbit_block`` default ``Uniform(-1, 1)`` priors
    (box half-width 1, area 4) -- passing custom ``priors={"h": ..., "k":
    ...}`` overrides to ``add_psk_orbit_block`` and then calling this
    function would silently mismatch the box-to-disk shift computed here.
    ``add_psk_orbit_block`` must also have been called with ``expose_hk=
    True`` -- otherwise ``h``/``k`` never reach this term's ``values`` dict
    at all and it raises ``TypeError`` (missing arguments) the first time
    it is evaluated.

    Parameters
    ----------
    model : moasarc.Model
        The same model ``add_psk_orbit_block`` was called on.
    e_max : float
        Must match the ``e_max`` intended for this coordinate's scientific
        prior (independent of, but conventionally equal to, any ``e_max``
        used elsewhere for a :class:`~moasarc.laps.kepler_prior.KeplerPriorBlock`
        built as this block's reference).
    priority : int
        Forwarded to ``model.prior()``.

    Returns
    -------
    callable
        The registered correction term (as ``model.prior()`` returns it).
    """
    if not 0.0 < e_max < 1.0:
        raise ValueError(f"e_max must be in (0, 1), got {e_max!r}")

    box_area = 4.0  # Uniform(-1, 1) x Uniform(-1, 1)
    log_shift = math.log(box_area) - (math.log(math.pi) + math.log(e_max))

    @model.prior(priority=priority)
    def _psk_disk_prior_correction(h, k):
        e = h * h + k * k
        if e > e_max:
            return -math.inf
        return log_shift

    return _psk_disk_prior_correction


def add_psk_a_bounds_prior(model, *, a_name: str = "a", a_min: float, a_max: float, priority: int = 10):
    """Register the target-side ``a_min < a < a_max`` cutoff (P4-2).

    ``.note/PSK_conventions.md`` section 4 and
    ``.note/PSK-LAPS_implementation_plan.md`` section 11.1 (option 1, the
    one this codebase uses): ``a``-bounds are a *target-side-only* hard
    cutoff, never folded into any reference's normalization ("sample-time
    reject" on the reference side is explicitly forbidden -- it would make
    the reference's normalization implicitly depend on other variables).
    This term therefore adds **zero** log-density inside ``[a_min, a_max]``
    (the log-uniform-in-``a`` prior itself is already fully accounted for
    by the flat prior registered on ``log_s`` -- see ``add_psk_orbit_block``'s
    module docstring's "single counting" note -- so this is a pure
    indicator cutoff, not an additional density factor) and ``-inf``
    outside.

    Requires ``a`` to have been exposed by ``add_psk_orbit_block(...,
    expose_a=a_name)``; a :class:`~moasarc.laps.kepler_prior.KeplerPriorBlock`
    reference never reads ``a`` at all, so it stays finite regardless of
    these bounds -- exactly the target/reference asymmetry option 1 requires.

    Parameters
    ----------
    model : moasarc.Model
    a_name : str
        The name ``a`` was exposed under (``add_psk_orbit_block``'s
        ``expose_a`` argument).
    a_min, a_max : float
        Hard bounds on the semi-major axis (same physical units as
        ``OrbitalContext.einstein_radius_physical``, e.g. AU).
    priority : int
        Forwarded to ``model.prior()``.

    Returns
    -------
    callable
        The registered cutoff term.
    """
    if not (0.0 < a_min < a_max):
        raise ValueError(f"a_min, a_max must satisfy 0 < a_min < a_max, got {a_min!r}, {a_max!r}")

    @model.prior(priority=priority)
    def _psk_a_bounds_cutoff(**values):
        a = values[a_name]
        if a < a_min or a > a_max:
            return -math.inf
        return 0.0

    return _psk_a_bounds_cutoff
