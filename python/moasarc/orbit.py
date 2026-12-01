"""Reusable circular-orbit sampler charts.

This module contains the first orbit-chart migration from the MB21333 HMC
work. It owns the sampler-coordinate boundary: the chart maps

``(DS_raw, z_v1, z_v2)``

to the old linear/manual coordinates

``(DS_raw, gamma1/gamma3, gamma2/gamma3)``.

The event-side conversion from this old sampler block to physical
``(g1, g2, g3)`` and a GAPMOE interface is provided separately by
``moasarc.orbit_physics.CircularOrbitPhysicalAdapter``. Keeping that conversion
outside this chart module prevents an event-specific likelihood, source-radius
model, or GAPMOE Jacobian from being silently duplicated here.

The velocity coordinates use the same radial construction as the reference
implementation: ``v = scales * z_v``, ``disk = tanh(|v|) v / |v|``, followed
by the standard inverse stereographic map onto the positive-gamma3 hemisphere.
The old ratio affine centre/scale is optional and is useful when reproducing a
historical manual-z chart.  It is not inferred from an event or a pilot.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import math
from pathlib import Path
import subprocess
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np


VELOCITY_STEREOGRAPHIC = "velocity_stereographic"
_CANONICAL_COORDINATE_ORDER = ("DS_raw", "z_v1", "z_v2")
_CANONICAL_OLD_ORDER = (
    "DS_raw",
    "gamma1_over_gamma3",
    "gamma2_over_gamma3",
)


def _as_float_array(value):
    """Convert integer/list inputs without changing traced inexact dtypes."""

    array = jnp.asarray(value)
    if not np.issubdtype(np.dtype(array.dtype), np.inexact):
        dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
        array = array.astype(dtype)
    return array


def _finite_scalar(value: Any, name: str) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a finite real scalar") from error
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def _positive_pair(values: Any, name: str) -> tuple[float, float]:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must contain two real values") from error
    if len(result) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    if not all(math.isfinite(value) and value > 0.0 for value in result):
        raise ValueError(f"{name} must contain finite positive values")
    return result


def _pair(values: Any, name: str) -> tuple[float, float]:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must contain two real values") from error
    if len(result) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain finite values")
    return result


def _permutation(order: tuple[str, ...], canonical: tuple[str, ...], name: str):
    if len(order) != len(canonical) or len(set(order)) != len(order):
        raise ValueError(f"{name} must be a permutation of {canonical}")
    if set(order) != set(canonical):
        raise ValueError(f"{name} must be a permutation of {canonical}")
    return tuple(order.index(item) for item in canonical)


def _branch_sign(value: Any) -> int:
    if value in (1, "+", "+1", "positive", "upper"):
        return 1
    if value in (-1, "-", "-1", "negative", "lower"):
        return -1
    raise ValueError("gamma3_branch must be +1/'positive' or -1/'negative'")


@dataclass(frozen=True)
class DSRawConfig:
    """Configuration for the scalar ``DS_raw`` coordinate.

    ``transform='identity'`` keeps the coordinate as a raw physical-distance
    coordinate.  ``transform='logit'`` reproduces the bounded MB21333 map
    ``DS = lower + (upper-lower) * sigmoid(DS_raw)``.  The DS transform is a
    separate physical map; it is intentionally *not* included in the chart
    Jacobian because both old and new orbit charts use the same ``DS_raw``
    coordinate.
    """

    transform: str = "identity"
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        transform = str(self.transform).lower()
        if transform == "bounded_logit":
            transform = "logit"
        if transform not in {"identity", "log", "logit"}:
            raise ValueError("DS transform must be 'identity', 'log', or 'logit'")
        object.__setattr__(self, "transform", transform)
        if transform == "logit":
            if self.lower is None or self.upper is None:
                raise ValueError("logit DS transform requires lower and upper")
            lower = _finite_scalar(self.lower, "DS lower")
            upper = _finite_scalar(self.upper, "DS upper")
            if not lower < upper:
                raise ValueError("DS lower must be smaller than DS upper")
            object.__setattr__(self, "lower", lower)
            object.__setattr__(self, "upper", upper)
        else:
            if self.lower is not None:
                object.__setattr__(self, "lower", _finite_scalar(self.lower, "DS lower"))
            if self.upper is not None:
                object.__setattr__(self, "upper", _finite_scalar(self.upper, "DS upper"))

    def forward(self, raw):
        """Map ``DS_raw`` to physical ``DS`` using JAX arithmetic."""

        raw = _as_float_array(raw)
        if self.transform == "identity":
            return raw
        if self.transform == "log":
            return jnp.exp(raw)
        return jnp.asarray(self.lower, dtype=raw.dtype) + (
            jnp.asarray(self.upper - self.lower, dtype=raw.dtype) * jax.nn.sigmoid(raw)
        )

    def inverse(self, distance: Any) -> float:
        """Return a concrete ``DS_raw`` value for a physical distance."""

        value = _finite_scalar(distance, "DS")
        if self.transform == "identity":
            return value
        if self.transform == "log":
            if value <= 0.0:
                raise ValueError("log DS transform requires DS > 0")
            return math.log(value)
        if not self.lower < value < self.upper:
            raise ValueError("DS must lie strictly inside the configured bounds")
        fraction = (value - self.lower) / (self.upper - self.lower)
        return math.log(fraction) - math.log1p(-fraction)

    def log_abs_det_jacobian(self, raw):
        """Return ``log|d DS / d DS_raw|`` for the physical DS map."""

        raw = _as_float_array(raw)
        if self.transform == "identity":
            return jnp.zeros_like(raw)
        if self.transform == "log":
            return raw
        width = jnp.asarray(self.upper - self.lower, dtype=raw.dtype)
        return jnp.log(width) + jax.nn.log_sigmoid(raw) + jax.nn.log_sigmoid(-raw)

    def metadata(self) -> dict[str, Any]:
        return {
            "transform": self.transform,
            "lower": self.lower,
            "upper": self.upper,
            "jacobian_included_in_orbit_chart": False,
        }


def _safe_radial_factor(radius, *, inverse: bool = False):
    """Stable radial factor at the origin for the two inverse maps."""

    radius = jnp.asarray(radius)
    safe = jnp.where(radius > 0.0, radius, jnp.ones_like(radius))
    upper = jnp.asarray(1.0, dtype=radius.dtype) - jnp.finfo(radius.dtype).eps
    if inverse:
        # atanh(r)/r = 1 + r^2/3 + O(r^4)
        direct = jnp.arctanh(jnp.clip(radius, 0.0, upper)) / safe
        series = 1.0 + radius * radius / 3.0
    else:
        # tanh(r)/r = 1 - r^2/3 + O(r^4)
        # Clipping the saturated tail keeps the positive-hemisphere n3
        # strictly nonzero for every finite floating-point input.
        direct = jnp.minimum(jnp.tanh(radius), upper) / safe
        series = 1.0 - radius * radius / 3.0
    return jnp.where(radius > 1e-8, direct, series)


def _open_tanh(radius):
    """Return ``tanh(radius)`` strictly below one in floating point."""

    radius = jnp.asarray(radius)
    upper = jnp.asarray(1.0, dtype=radius.dtype) - jnp.finfo(radius.dtype).eps
    return jnp.minimum(jnp.tanh(radius), upper)


def _smooth_norm(values):
    """A norm with a zero-safe derivative for the radial chart formulas."""

    values = _as_float_array(values)
    dtype = values.dtype
    epsilon = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    # Scale before squaring so finite inputs near the largest representable
    # value do not overflow.  The zero branch supplies the same smooth epsilon
    # regularization used by the ordinary formula at the origin.
    scale = jnp.max(jnp.abs(values), axis=-1)
    safe_scale = jnp.where(scale > 0.0, scale, jnp.ones_like(scale))
    scaled = values / safe_scale[..., None]
    epsilon_ratio = epsilon / safe_scale
    return safe_scale * jnp.sqrt(
        jnp.sum(scaled * scaled, axis=-1) + epsilon_ratio * epsilon_ratio
    )


def inverse_stereographic_velocity(
    velocity,
    *,
    gamma3_branch: int | str = 1,
):
    """Map unconstrained ``R²`` velocity coordinates to a unit direction.

    The default branch has ``n3 > 0``.  Selecting ``gamma3_branch=-1`` gives
    the reflected lower hemisphere while preserving the same two old ratios.
    The function is JAX-traceable and has a finite value at the origin.
    """

    sign = _branch_sign(gamma3_branch)
    velocity = _as_float_array(velocity)
    if velocity.shape[-1:] != (2,):
        raise ValueError("velocity must have a final dimension of length two")
    radius = _smooth_norm(velocity)
    safe_radius = jnp.where(radius > 0.0, radius, jnp.ones_like(radius))
    # Multiply the bounded radius by the unit vector rather than forming
    # tanh(radius)/radius first.  The latter can underflow for a finite input
    # near the largest representable value even though the direction is valid.
    disk = _open_tanh(radius)[..., None] * velocity / safe_radius[..., None]
    disk_sq = jnp.sum(disk * disk, axis=-1)
    denominator = 1.0 + disk_sq
    positive = jnp.stack(
        (
            2.0 * disk[..., 0] / denominator,
            2.0 * disk[..., 1] / denominator,
            (1.0 - disk_sq) / denominator,
        ),
        axis=-1,
    )
    return jnp.asarray(sign, dtype=positive.dtype) * positive


def velocity_to_stereographic(
    gamma,
    *,
    gamma3_branch: int | str = 1,
):
    """Map a nonzero velocity vector on one branch to unconstrained ``R²``."""

    sign = _branch_sign(gamma3_branch)
    gamma = _as_float_array(gamma)
    if gamma.shape[-1:] != (3,):
        raise ValueError("gamma must have a final dimension of length three")
    norm = _smooth_norm(gamma)
    safe_norm = jnp.where(norm > 0.0, norm, jnp.ones_like(norm))
    direction = jnp.asarray(sign, dtype=gamma.dtype)[..., None] * gamma / safe_norm[..., None]
    denominator = 1.0 + direction[..., 2]
    safe_denominator = jnp.where(
        jnp.abs(denominator) > 1e-15,
        denominator,
        jnp.ones_like(denominator),
    )
    disk = direction[..., :2] / safe_denominator[..., None]
    radius = _smooth_norm(disk)
    disk_factor = _safe_radial_factor(radius, inverse=True)
    return disk_factor[..., None] * disk


def _runtime_provenance() -> dict[str, str]:
    try:
        version = importlib.metadata.version("moasarc")
    except importlib.metadata.PackageNotFoundError:
        version = "unavailable"
    package_root = Path(__file__).resolve().parents[2]
    commit = "unavailable"
    try:
        completed = subprocess.run(
            ["git", "-C", str(package_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            commit = completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {"package": "moasarc", "version": version, "commit": commit}


class VelocityStereographicOrbitChart:
    """The MB21333 ``DS_raw + velocity direction`` orbit chart.

    Parameters
    ----------
    ds_config:
        Optional physical-distance configuration.  It is used by
        :meth:`ds_from_raw` and recorded in metadata; it is not part of the
        old/new chart Jacobian because ``DS_raw`` is carried unchanged.
    velocity_scales:
        Positive scales multiplying ``(z_v1, z_v2)`` before the radial
        stereographic map.  These are sampler-coordinate scales, not a
        physical gamma magnitude.
    old_ratio_center, old_ratio_scales:
        Affine convention for the old ratio coordinates.  Set these to the
        historical manual-chart centre/scales to reproduce MB21333 exactly;
        the defaults represent uncentred physical ratios.
    gamma3_branch:
        ``+1``/``"positive"`` selects ``n3 > 0``.  ``-1`` selects the
        reflected branch.  Ratios are unchanged by this reflection.
    lom_reference_epoch:
        Event/reference epoch recorded in metadata.  The chart does not
        evaluate the Kepler geometry or alter this value.
    """

    name = VELOCITY_STEREOGRAPHIC

    def __init__(
        self,
        *,
        ds_config: DSRawConfig | None = None,
        ds_bounds: tuple[float, float] | None = None,
        velocity_scales=(1.0, 1.0),
        old_ratio_center=(0.0, 0.0),
        old_ratio_scales=(1.0, 1.0),
        gamma3_branch: int | str = 1,
        lom_reference_epoch: float | None = None,
        coordinate_order: tuple[str, str, str] = _CANONICAL_COORDINATE_ORDER,
        old_coordinate_order: tuple[str, str, str] = _CANONICAL_OLD_ORDER,
    ):
        if ds_config is not None and ds_bounds is not None:
            raise TypeError("provide either ds_config or ds_bounds, not both")
        if ds_bounds is not None:
            if len(ds_bounds) != 2:
                raise ValueError("ds_bounds must contain exactly two values")
            ds_config = DSRawConfig("logit", ds_bounds[0], ds_bounds[1])
        self.ds_config = ds_config or DSRawConfig()
        self.velocity_scales = _positive_pair(velocity_scales, "velocity_scales")
        self.old_ratio_center = _pair(old_ratio_center, "old_ratio_center")
        self.old_ratio_scales = _positive_pair(old_ratio_scales, "old_ratio_scales")
        self.gamma3_branch = _branch_sign(gamma3_branch)
        self.lom_reference_epoch = (
            None
            if lom_reference_epoch is None
            else _finite_scalar(lom_reference_epoch, "lom_reference_epoch")
        )
        self.coordinate_order = tuple(coordinate_order)
        self.old_coordinate_order = tuple(old_coordinate_order)
        self._new_permutation = _permutation(
            self.coordinate_order,
            _CANONICAL_COORDINATE_ORDER,
            "coordinate_order",
        )
        self._old_permutation = _permutation(
            self.old_coordinate_order,
            _CANONICAL_OLD_ORDER,
            "old_coordinate_order",
        )
        # Build the small fixed-shape AD transform once.  The resulting
        # callable is reused by every target evaluation and can be inlined by
        # the surrounding JIT, rather than recreating ``jax.jacfwd`` in the
        # hot path.
        self._jacobian_fn = jax.jit(jax.jacfwd(self.forward))
        self._provenance = _runtime_provenance()

    @staticmethod
    def _canonical(values, permutation):
        values = _as_float_array(values)
        if values.shape[-1:] != (3,):
            raise ValueError("orbit chart coordinates must have a final dimension of length three")
        return values[..., jnp.asarray(permutation, dtype=jnp.int32)]

    @staticmethod
    def _restore(values, permutation):
        values = jnp.asarray(values)
        result = jnp.empty_like(values)
        # ``permutation`` gives canonical index for each canonical name in the
        # supplied order.  Scatter keeps this JAX-compatible under vmap/jit.
        for canonical_index, supplied_index in enumerate(permutation):
            result = result.at[..., supplied_index].set(values[..., canonical_index])
        return result

    def direction_from_new(self, coordinates):
        """Return the signed unit direction represented by new coordinates."""

        canonical = self._canonical(coordinates, self._new_permutation)
        velocity = canonical[..., 1:] * jnp.asarray(self.velocity_scales)
        return inverse_stereographic_velocity(
            velocity,
            gamma3_branch=self.gamma3_branch,
        )

    def ratios_from_new(self, coordinates):
        direction = self.direction_from_new(coordinates)
        n3 = direction[..., 2]
        # The branch convention guarantees a nonzero signed n3 for finite
        # regular coordinates.  The safe denominator keeps traced invalid
        # points finite long enough for the target to return -inf cleanly.
        safe_n3 = jnp.where(
            jnp.abs(n3) > jnp.finfo(direction.dtype).tiny,
            n3,
            jnp.copysign(jnp.finfo(direction.dtype).tiny, n3 + 1e-30),
        )
        return direction[..., :2] / safe_n3[..., None]

    def ratios_from_old(self, coordinates):
        """Return physical ``(gamma1/gamma3, gamma2/gamma3)`` ratios.

        ``forward`` returns the old *sampler* coordinates.  When a historical
        manual chart used a nonzero centre or non-unit scales, those values
        are affine-standardized in the old block.  Physical adapters should
        call this method before applying an event-specific gamma scale rather
        than treating the standardized coordinates as ratios directly.
        """

        canonical = self._canonical(coordinates, self._old_permutation)
        centre = jnp.asarray(self.old_ratio_center, dtype=canonical.dtype)
        scales = jnp.asarray(self.old_ratio_scales, dtype=canonical.dtype)
        return canonical[..., 1:] * scales + centre

    def direction_from_old(self, coordinates):
        """Return the unit direction represented by old sampler coordinates."""

        ratios = self.ratios_from_old(coordinates)
        raw_direction = jnp.concatenate(
            (
                ratios,
                jnp.ones((*ratios.shape[:-1], 1), dtype=ratios.dtype),
            ),
            axis=-1,
        )
        norm = _smooth_norm(raw_direction)
        return (
            jnp.asarray(self.gamma3_branch, dtype=raw_direction.dtype)
            * raw_direction
            / norm[..., None]
        )

    def forward(self, coordinates):
        """Map new coordinates to old manual-chart coordinates."""

        canonical = self._canonical(coordinates, self._new_permutation)
        ratios = self.ratios_from_new(coordinates)
        centre = jnp.asarray(self.old_ratio_center, dtype=canonical.dtype)
        scales = jnp.asarray(self.old_ratio_scales, dtype=canonical.dtype)
        old_canonical = jnp.concatenate(
            (canonical[..., :1], (ratios - centre) / scales),
            axis=-1,
        )
        return self._restore(old_canonical, self._old_permutation)

    decode = forward

    def inverse(self, old_coordinates):
        """Map old manual-chart coordinates to new coordinates."""

        old_canonical = self._canonical(old_coordinates, self._old_permutation)
        centre = jnp.asarray(self.old_ratio_center, dtype=old_canonical.dtype)
        scales = jnp.asarray(self.old_ratio_scales, dtype=old_canonical.dtype)
        ratios = old_canonical[..., 1:] * scales + centre
        direction = self.direction_from_old(old_coordinates)
        velocity = velocity_to_stereographic(
            direction,
            gamma3_branch=self.gamma3_branch,
        )
        new_canonical = jnp.concatenate(
            (old_canonical[..., :1], velocity / jnp.asarray(self.velocity_scales)),
            axis=-1,
        )
        return self._restore(new_canonical, self._new_permutation)

    encode = inverse

    def jacobian(self, coordinates):
        """Return ``d(old_coordinates)/d(new_coordinates)`` by JAX AD."""

        return self._jacobian_fn(_as_float_array(coordinates))

    def log_abs_det_jacobian(self, coordinates):
        """Return the exact chart term ``log|det d(old)/d(new)|``."""

        sign, logdet = jnp.linalg.slogdet(self.jacobian(coordinates))
        valid = (sign != 0.0) & jnp.isfinite(logdet)
        return jnp.where(valid, logdet, -jnp.inf)

    # Explicit aliases make the Jacobian convention hard to misread at call
    # sites and in integration tests.
    log_abs_det_old_wrt_new = log_abs_det_jacobian

    def compose_target(self, old_target: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """Wrap an old-chart target with the exact change-of-variables term."""

        if not callable(old_target):
            raise TypeError("old_target must be callable")

        def new_target(coordinates):
            coordinates = jnp.asarray(coordinates)
            old_value = jnp.asarray(old_target(self.forward(coordinates)))
            return old_value + self.log_abs_det_jacobian(coordinates)

        new_target.__name__ = "velocity_stereographic_target"
        return new_target

    target = compose_target

    def ds_from_raw(self, ds_raw):
        return self.ds_config.forward(ds_raw)

    def raw_from_ds(self, distance: Any) -> float:
        return self.ds_config.inverse(distance)

    def log_abs_det_ds_d_raw(self, ds_raw):
        return self.ds_config.log_abs_det_jacobian(ds_raw)

    def gamma_from_direction(self, coordinates, speed):
        """Apply a caller-supplied physical speed to the chart direction."""

        speed = jnp.asarray(speed)
        return self.direction_from_new(coordinates) * speed[..., None]

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "coordinate_order": list(self.coordinate_order),
            "old_coordinate_order": list(self.old_coordinate_order),
            "velocity_scales": list(self.velocity_scales),
            "old_ratio_center": list(self.old_ratio_center),
            "old_ratio_scales": list(self.old_ratio_scales),
            "gamma3_branch": self.gamma3_branch,
            "n3_convention": "positive" if self.gamma3_branch > 0 else "negative",
            "ds": self.ds_config.metadata(),
            "lom_reference_epoch": self.lom_reference_epoch,
            "jacobian_convention": "log|det d(old_coordinates)/d(new_coordinates)|",
            "ds_jacobian_included": False,
            "velocity_scale_jacobian_included": True,
            "provenance": dict(self._provenance),
        }


def velocity_stereographic_log_abs_det_jacobian(
    coordinates,
    *,
    velocity_scales=(1.0, 1.0),
    old_ratio_center=(0.0, 0.0),
    old_ratio_scales=(1.0, 1.0),
    gamma3_branch: int | str = 1,
):
    """Functional convenience wrapper for the chart Jacobian."""

    chart = VelocityStereographicOrbitChart(
        velocity_scales=velocity_scales,
        old_ratio_center=old_ratio_center,
        old_ratio_scales=old_ratio_scales,
        gamma3_branch=gamma3_branch,
    )
    return chart.log_abs_det_jacobian(coordinates)


__all__ = [
    "DSRawConfig",
    "VELOCITY_STEREOGRAPHIC",
    "VelocityStereographicOrbitChart",
    "inverse_stereographic_velocity",
    "velocity_stereographic_log_abs_det_jacobian",
    "velocity_to_stereographic",
]
