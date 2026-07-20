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

__all__ = ["add_psk_orbit_block", "DEFAULT_PSK_TARGETS"]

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
        return out

    return block
