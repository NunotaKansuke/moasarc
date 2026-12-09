"""Physical orbit adapters for the reusable orbit charts.

The velocity-stereographic chart owns only the sampler-coordinate change of
variables.  This module owns the event/context-dependent part of the old
MB21333 circular HMC map: converting the old ratio block, ``theta_star``, and
parallax into a physical ``gamma=(g1,g2,g3)`` vector and the ordered circular
gapmoe light-curve vector.

No theta-star relation is inferred here.  A caller supplies the realized
``theta_star`` (including whatever stochastic scatter its model samples), and
the adapters preserve it unchanged.  The Kepler Galactic adapter below is the
MOASARC-owned replacement for the old gapmoe light-curve-to-Galactic map: it
receives the already decoded light-curve values, returns the final physical
coordinates, and contributes that map's Jacobian exactly once.  gapmoe is then
used only as a density provider on those final physical coordinates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Protocol

import numpy as np

import jax
import jax.numpy as jnp

from .orbit import (
    DSRawConfig,
    VelocityStereographicOrbitChart,
    _as_float_array,
    _finite_scalar,
    _permutation,
    _branch_sign,
    _runtime_provenance,
)


MB21333_KAPPA = 8.1429
MB21333_GRAVITATIONAL_CONSTANT = 2.959122082855911e-4
MB21333_RHO_MAX = 0.1
MB21333_DAYS_PER_YEAR = 365.25

_THETA_ORDER = (
    "t0",
    "log_tE",
    "u0",
    "log_q",
    "log_s",
    "rho_raw",
    "alpha",
)
_GAPMOE_CIRCULAR_ORDER = (
    "t0",
    "tE",
    "u0",
    "rho",
    "q",
    "s",
    "alpha",
    "piEN",
    "piEE",
    "g1",
    "g2",
    "g3",
)
_GAPMOE_KEPLER_ORDER = _GAPMOE_CIRCULAR_ORDER + ("lom_szs", "lom_ar")
_PHYSICAL_THETA_ORDER = ("t0", "tE", "u0", "rho", "q", "s", "alpha")


class OrbitPhysicalAdapterProtocol(Protocol):
    """Common contract consumed by :class:`ParameterizationPlan`.

    Adapters decode a named raw orbit block plus already-decoded model context.
    They return only derived physical orbit values and the Jacobian owned by
    that raw-to-orbit map.  Priors on raw coordinates and any downstream
    gapmoe LC-to-physical Jacobian remain outside this contract.
    """

    name: str
    kind: str
    sampler_coordinate_names: tuple[str, ...]
    physical_output_names: tuple[str, ...]
    context_requirements: tuple[str, ...]

    def decode_values(self, values: Mapping[str, Any], *, safe: bool = False):
        ...

    def encode(self, values: Mapping[str, Any]):
        ...

    def metadata(self) -> dict[str, Any]:
        ...


def rebase_kepler_reference(
    separation,
    angle,
    w1,
    w2,
    w3,
    line_of_sight_ratio,
    semimajor_axis_ratio,
    from_epoch,
    to_epoch,
):
    """Convert a natural Kepler state between reference epochs.

    This public boundary converts ``(s, alpha, g1, g2, g3, r_s, a_s)``
    together.  It is useful when importing a legacy chain whose orbital state
    was defined at a sampled ``t0`` into a target with a fixed ``t_ref``.
    The dynamics remain the MOASARC Kepler kernel; no event-specific
    coordinate algebra belongs in the caller.
    """

    from ._orbits import rebase_kepler_reference as _rebase

    return _rebase(
        separation,
        angle,
        w1,
        w2,
        w3,
        line_of_sight_ratio,
        semimajor_axis_ratio,
        from_epoch,
        to_epoch,
    )


def rebase_parallax_reference(
    t0,
    tE,
    u0,
    alpha,
    piEN,
    piEE,
    from_epoch,
    to_epoch,
    ra_deg,
    dec_deg,
    *,
    from_observer=None,
    to_observer=None,
):
    """Convert rectilinear parallax coordinates between epochs and observer tangents.

    Use a spacecraft Site for its local observer frame and None for Earth.

    This wrapper keeps legacy-chain importers out of the prepared-geometry
    implementation.  The returned ``ParallaxReferenceState`` contains the
    transformed six physical values and ``frame_rotation`` for composition
    with a separately rebased Kepler lens orbit.
    """

    from ._geometry import rebase_parallax_reference as _rebase

    return _rebase(
        t0,
        tE,
        u0,
        alpha,
        piEN,
        piEE,
        from_epoch,
        to_epoch,
        ra_deg,
        dec_deg,
        from_observer=from_observer,
        to_observer=to_observer,
    )


def _theta_from_named_values(values: Mapping[str, Any], config):
    """Assemble the adapter's canonical log/rho-raw theta from model values.

    MOASARC's public geometry names are physical (``tE``, ``rho``, ``q``,
    ``s``), while the historical MB21333 helper used log/interval coordinates.
    The low-level adapter still accepts the historical vector unchanged; this
    bridge lets the compiled target use ordinary MOASARC physical names without
    asking callers to write another closure.
    """

    supplied_order = tuple(config.theta_coordinate_order)
    if all(name in values for name in supplied_order):
        return jnp.stack([jnp.asarray(values[name]) for name in supplied_order], axis=-1)
    required = set(_PHYSICAL_THETA_ORDER)
    if not required.issubset(values):
        missing = sorted(required - set(values))
        raise ValueError(
            "orbit adapter context is missing theta values: " + ", ".join(missing)
        )
    theta_physical = jnp.stack(
        (
            jnp.asarray(values["t0"]),
            jnp.asarray(values["tE"]),
            jnp.asarray(values["u0"]),
            jnp.asarray(values["rho"]),
            jnp.asarray(values["q"]),
            jnp.asarray(values["s"]),
            jnp.asarray(values["alpha"]),
        ),
        axis=-1,
    )
    canonical = _theta_to_canonical(theta_physical, config, physical=True)
    permutation = _permutation(
        config.theta_coordinate_order, _THETA_ORDER, "theta_coordinate_order"
    )
    return _restore_permutation(canonical, permutation)


def _theta_to_canonical(theta, config, *, physical=False):
    """Return canonical ``(t0, log_tE, u0, log_q, log_s, rho_raw, alpha)``."""

    theta = _as_float_array(theta)
    if physical:
        if theta.shape[-1:] != (7,):
            raise ValueError("physical theta must have a final dimension of length seven")
        t0, t_e, u0, rho, q, s, alpha = [theta[..., index] for index in range(7)]
        fraction = rho / jnp.asarray(config.rho_max, dtype=theta.dtype)
        tiny = jnp.finfo(theta.dtype).tiny
        fraction = jnp.clip(fraction, tiny, 1.0 - jnp.finfo(theta.dtype).eps)
        return jnp.stack(
            (
                t0,
                jnp.log(jnp.maximum(t_e, tiny)),
                u0,
                jnp.log(jnp.maximum(q, tiny)),
                jnp.log(jnp.maximum(s, tiny)),
                jnp.log(fraction) - jnp.log1p(-fraction),
                alpha,
            ),
            axis=-1,
        )
    if theta.shape[-1:] != (7,):
        raise ValueError("theta must have a final dimension of length seven")
    permutation = _permutation(config.theta_coordinate_order, _THETA_ORDER, "theta_coordinate_order")
    return theta[..., jnp.asarray(permutation, dtype=jnp.int32)]


def _positive_scalar(value: Any, name: str) -> float:
    result = _finite_scalar(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _canonical_named(values, order, canonical, name):
    values = _as_float_array(values)
    if values.shape[-1:] != (len(canonical),):
        raise ValueError(
            f"{name} must have a final dimension of length {len(canonical)}"
        )
    permutation = _permutation(tuple(order), tuple(canonical), name)
    return values[..., jnp.asarray(permutation, dtype=jnp.int32)]


def _restore_named(values, order, canonical):
    values = jnp.asarray(values)
    permutation = _permutation(tuple(order), tuple(canonical), "coordinate_order")
    return _restore_permutation(values, permutation)


def _restore_permutation(values, permutation):
    values = jnp.asarray(values)
    result = jnp.empty_like(values)
    for canonical_index, supplied_index in enumerate(permutation):
        result = result.at[..., supplied_index].set(values[..., canonical_index])
    return result


@dataclass(frozen=True)
class CircularOrbitAdapterConfig:
    """Configuration for the event-side circular physical map.

    The defaults reproduce the physical constants and DS interval used by
    the MB21333 driver.  The sampler-side chart is still configured
    separately, so a generic MOASARC chart is not forced to inherit an event's
    bounds or coordinate calibration.

    ``ds_raw_center`` and ``ds_raw_scale`` describe the old HMC context's
    affine map from the chart's first coordinate to the raw coordinate passed
    to the historical ``gamma_from_ds_ratios`` helper.  They default to an
    identity map, which is the natural MOASARC contract.
    """

    ds_config: DSRawConfig = field(
        default_factory=lambda: DSRawConfig("logit", 0.1, 15.9)
    )
    rho_max: float = MB21333_RHO_MAX
    kappa: float = MB21333_KAPPA
    gravitational_constant: float = MB21333_GRAVITATIONAL_CONSTANT
    days_per_year: float = MB21333_DAYS_PER_YEAR
    ds_raw_center: float = 0.0
    ds_raw_scale: float = 1.0
    theta_coordinate_order: tuple[str, ...] = _THETA_ORDER
    gapmoe_coordinate_order: tuple[str, ...] = _GAPMOE_CIRCULAR_ORDER
    theta_star_name: str = "theta_star"
    pi_en_name: str = "piEN"
    pi_ee_name: str = "piEE"
    lom_reference_epoch: float | None = None

    def __post_init__(self):
        if not isinstance(self.ds_config, DSRawConfig):
            raise TypeError("ds_config must be a DSRawConfig")
        object.__setattr__(self, "rho_max", _positive_scalar(self.rho_max, "rho_max"))
        object.__setattr__(self, "kappa", _positive_scalar(self.kappa, "kappa"))
        object.__setattr__(
            self,
            "gravitational_constant",
            _positive_scalar(self.gravitational_constant, "gravitational_constant"),
        )
        object.__setattr__(
            self,
            "days_per_year",
            _positive_scalar(self.days_per_year, "days_per_year"),
        )
        object.__setattr__(
            self, "ds_raw_center", _finite_scalar(self.ds_raw_center, "ds_raw_center")
        )
        object.__setattr__(
            self, "ds_raw_scale", _positive_scalar(self.ds_raw_scale, "ds_raw_scale")
        )
        for name in ("theta_star_name", "pi_en_name", "pi_ee_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if self.lom_reference_epoch is not None:
            object.__setattr__(
                self,
                "lom_reference_epoch",
                _finite_scalar(self.lom_reference_epoch, "lom_reference_epoch"),
            )
        theta_order = tuple(self.theta_coordinate_order)
        gapmoe_order = tuple(self.gapmoe_coordinate_order)
        _permutation(theta_order, _THETA_ORDER, "theta_coordinate_order")
        _permutation(gapmoe_order, _GAPMOE_CIRCULAR_ORDER, "gapmoe_coordinate_order")
        object.__setattr__(self, "theta_coordinate_order", theta_order)
        object.__setattr__(self, "gapmoe_coordinate_order", gapmoe_order)

    def metadata(self) -> dict[str, Any]:
        return {
            "ds": self.ds_config.metadata(),
            "rho_max": self.rho_max,
            "kappa": self.kappa,
            "gravitational_constant": self.gravitational_constant,
            "days_per_year": self.days_per_year,
            "ds_raw_center": self.ds_raw_center,
            "ds_raw_scale": self.ds_raw_scale,
            "theta_coordinate_order": list(self.theta_coordinate_order),
            "gapmoe_coordinate_order": list(self.gapmoe_coordinate_order),
            "theta_star_name": self.theta_star_name,
            "pi_en_name": self.pi_en_name,
            "pi_ee_name": self.pi_ee_name,
            "lom_reference_epoch": self.lom_reference_epoch,
        }


class CircularOrbitState(NamedTuple):
    """Differentiable output of :class:`CircularOrbitPhysicalAdapter`."""

    orbit_raw: Any
    ds: Any
    rho: Any
    theta_star: Any
    theta_e: Any
    pi_e: Any
    ml: Any
    orbital_scale: Any
    rate_squared: Any
    gamma: Any
    gapmoe_coordinates: Any
    gamma_jacobian_sign: Any
    log_abs_det_gamma_wrt_old: Any


def circular_orbit_scale_squared(
    orbit_raw,
    theta,
    theta_star,
    pi_en,
    pi_ee,
    *,
    rho_max: float = MB21333_RHO_MAX,
    kappa: float = MB21333_KAPPA,
    gravitational_constant: float = MB21333_GRAVITATIONAL_CONSTANT,
    safe: bool = False,
    ds_config: DSRawConfig | None = None,
):
    """Return ``(DS, rate_squared)`` from the historical circular formulas.

    ``orbit_raw`` is ordered as ``(DS_raw, gamma1/gamma3,
    gamma2/gamma3)``.  The ratio entries are physical ratios, not the
    affine-standardized coordinates emitted by a chart; use
    :meth:`VelocityStereographicOrbitChart.ratios_from_old` at that boundary.
    """

    orbit_raw = _as_float_array(orbit_raw)
    theta = _as_float_array(theta)
    theta_star = _as_float_array(theta_star)
    pi_en = _as_float_array(pi_en)
    pi_ee = _as_float_array(pi_ee)
    if orbit_raw.shape[-1:] != (3,):
        raise ValueError("orbit_raw must have a final dimension of length three")
    if theta.shape[-1:] != (7,):
        raise ValueError("theta must have a final dimension of length seven")

    config = CircularOrbitAdapterConfig(
        ds_config=(
            DSRawConfig("logit", 0.1, 15.9)
            if ds_config is None
            else ds_config
        ),
        rho_max=rho_max,
        kappa=kappa,
        gravitational_constant=gravitational_constant,
    )
    values = _scale_squared_with_config(
        orbit_raw,
        theta,
        theta_star,
        pi_en,
        pi_ee,
        config,
        safe=safe,
    )
    return values[0], values[-1]


def _scale_squared_with_config(
    orbit_raw,
    theta,
    theta_star,
    pi_en,
    pi_ee,
    config: CircularOrbitAdapterConfig,
    *,
    safe: bool = False,
):
    orbit_raw = _as_float_array(orbit_raw)
    theta = _as_float_array(theta)
    theta_star = _as_float_array(theta_star)
    pi_en = _as_float_array(pi_en)
    pi_ee = _as_float_array(pi_ee)
    dtype = jnp.result_type(
        orbit_raw.dtype, theta.dtype, theta_star.dtype, pi_en.dtype, pi_ee.dtype
    )
    orbit_raw = orbit_raw.astype(dtype)
    theta = theta.astype(dtype)
    theta_star = theta_star.astype(dtype)
    pi_en = pi_en.astype(dtype)
    pi_ee = pi_ee.astype(dtype)
    ds = config.ds_config.forward(orbit_raw[..., 0])
    rho = jnp.asarray(config.rho_max, dtype=dtype) * jax.nn.sigmoid(theta[..., 5])
    if safe:
        rho = jnp.maximum(rho, jnp.finfo(dtype).tiny)
    theta_e = theta_star / rho
    pi_e = jnp.hypot(pi_en, pi_ee)
    if safe:
        pi_e = jnp.maximum(pi_e, jnp.finfo(dtype).tiny)
    ml = theta_e / jnp.asarray(config.kappa, dtype=dtype) / pi_e
    orbital_scale = pi_e + 1.0 / (ds * theta_e)
    rate_squared = (
        orbital_scale**3
        * ml
        * jnp.asarray(config.gravitational_constant, dtype=dtype)
        / jnp.exp(theta[..., 4]) ** 3
    )
    if safe:
        rate_squared = jnp.maximum(rate_squared, jnp.finfo(dtype).tiny)
    return ds, rho, theta_e, pi_e, ml, orbital_scale, rate_squared


def _gamma_from_raw_with_config(
    orbit_raw,
    theta,
    theta_star,
    pi_en,
    pi_ee,
    config: CircularOrbitAdapterConfig,
    gamma3_branch: int,
    *,
    safe: bool = False,
):
    (ds, rho, theta_e, pi_e, ml, orbital_scale, rate_squared) = (
        _scale_squared_with_config(
            orbit_raw,
            theta,
            theta_star,
            pi_en,
            pi_ee,
            config,
            safe=safe,
        )
    )
    del ds, rho, theta_e, pi_e, ml, orbital_scale
    ratio1 = orbit_raw[..., 1]
    ratio2 = orbit_raw[..., 2]
    gamma_ratio = jnp.sqrt(1.0 + ratio1**2)
    denominator = gamma_ratio * (1.0 + ratio1**2 + ratio2**2)
    gamma3_abs = jnp.sqrt(rate_squared / denominator)
    gamma3 = jnp.asarray(gamma3_branch, dtype=gamma3_abs.dtype) * gamma3_abs
    ones = jnp.ones_like(ratio1)
    return gamma3[..., None] * jnp.stack((ratio1, ratio2, ones), axis=-1)


def circular_gamma_from_ratios(
    orbit_raw,
    theta,
    theta_star,
    pi_en,
    pi_ee,
    *,
    ds_config: DSRawConfig | None = None,
    rho_max: float = MB21333_RHO_MAX,
    kappa: float = MB21333_KAPPA,
    gravitational_constant: float = MB21333_GRAVITATIONAL_CONSTANT,
    gamma3_branch: int | str = 1,
    safe: bool = False,
):
    """Functional form of the old circular ratio-to-gamma mapping."""

    config = CircularOrbitAdapterConfig(
        ds_config=(
            DSRawConfig("logit", 0.1, 15.9)
            if ds_config is None
            else ds_config
        ),
        rho_max=rho_max,
        kappa=kappa,
        gravitational_constant=gravitational_constant,
    )
    return _gamma_from_raw_with_config(
        orbit_raw,
        theta,
        theta_star,
        pi_en,
        pi_ee,
        config,
        _branch_sign(gamma3_branch),
        safe=safe,
    )


def hmc_to_circular_log_abs_det_jacobian(
    theta,
    lens_coordinate_scales,
    pi_scales,
    gamma_log_abs_det,
    *,
    rho_max: float = MB21333_RHO_MAX,
):
    """Return the old HMC-to-circular-LC complementary Jacobian.

    This is the reusable transcription of
    ``hmc_to_circular_log_jacobian`` from the MB21333 driver.  ``theta`` is in
    canonical order ``(t0,log_tE,u0,log_q,log_s,rho_raw,alpha)`` and
    ``gamma_log_abs_det`` must already be the determinant of the physical
    gamma map with respect to the old orbit sampler block.  The function does
    not add a theta-star term or gapmoe's LC-to-physical Jacobian.
    """

    theta = _as_float_array(theta)
    lens_scales = _as_float_array(lens_coordinate_scales)
    pi_scales = _as_float_array(pi_scales)
    if theta.shape[-1:] != (7,):
        raise ValueError("theta must have a final dimension of length seven")
    if lens_scales.shape[-1:] != (7,):
        raise ValueError("lens_coordinate_scales must have a final dimension of length seven")
    if pi_scales.shape[-1:] != (2,):
        raise ValueError("pi_scales must have a final dimension of length two")
    rho = jnp.asarray(rho_max, dtype=theta.dtype) * jax.nn.sigmoid(theta[..., 5])
    log_lens = (
        jnp.log(jnp.abs(lens_scales[0]))
        + jnp.log(jnp.abs(lens_scales[2]))
        + jnp.log(jnp.abs(lens_scales[6]))
        + jnp.log(jnp.exp(theta[..., 1]) * jnp.abs(lens_scales[1]))
        + jnp.log(jnp.exp(theta[..., 3]) * jnp.abs(lens_scales[3]))
        + jnp.log(jnp.exp(theta[..., 4]) * jnp.abs(lens_scales[4]))
        + jnp.log(
            rho
            * (1.0 - rho / jnp.asarray(rho_max, dtype=theta.dtype))
            * jnp.abs(lens_scales[5])
        )
    )
    return log_lens + jnp.sum(jnp.log(jnp.abs(pi_scales))) + gamma_log_abs_det


class CircularOrbitPhysicalAdapter:
    """Connect an old orbit chart to physical gamma and gapmoe LC values.

    Parameters
    ----------
    chart:
        The sampler chart whose ``forward`` output is an old, affine
        standardized orbit block.
    config:
        Event-side constants and raw-DS calibration.  When omitted, the
        chart's DS transform is reused with an identity raw-DS calibration.
        Pass :class:`CircularOrbitAdapterConfig` explicitly to reproduce the
        historical MB21333 context exactly.
    """

    name = "circular_orbit_physical_adapter"

    def __init__(
        self,
        chart: VelocityStereographicOrbitChart,
        *,
        config: CircularOrbitAdapterConfig | None = None,
        ds_config: DSRawConfig | None = None,
        ds_bounds: tuple[float, float] | None = None,
        ds_raw_center: float | None = None,
        ds_raw_scale: float | None = None,
        rho_max: float | None = None,
        kappa: float | None = None,
        gravitational_constant: float | None = None,
        days_per_year: float | None = None,
        theta_coordinate_order: tuple[str, ...] | None = None,
        gapmoe_coordinate_order: tuple[str, ...] | None = None,
    ):
        if not isinstance(chart, VelocityStereographicOrbitChart):
            raise TypeError("chart must be a VelocityStereographicOrbitChart")
        overrides = (
            ds_config,
            ds_bounds,
            ds_raw_center,
            ds_raw_scale,
            rho_max,
            kappa,
            gravitational_constant,
            days_per_year,
            theta_coordinate_order,
            gapmoe_coordinate_order,
        )
        if config is not None and any(value is not None for value in overrides):
            raise TypeError("config cannot be combined with adapter configuration overrides")
        if config is None:
            if ds_config is not None and ds_bounds is not None:
                raise TypeError("provide either ds_config or ds_bounds, not both")
            selected_ds = ds_config
            if ds_bounds is not None:
                if len(ds_bounds) != 2:
                    raise ValueError("ds_bounds must contain exactly two values")
                selected_ds = DSRawConfig("logit", ds_bounds[0], ds_bounds[1])
            if selected_ds is None:
                selected_ds = chart.ds_config
            config = CircularOrbitAdapterConfig(
                ds_config=selected_ds,
                ds_raw_center=0.0 if ds_raw_center is None else ds_raw_center,
                ds_raw_scale=1.0 if ds_raw_scale is None else ds_raw_scale,
                rho_max=MB21333_RHO_MAX if rho_max is None else rho_max,
                kappa=MB21333_KAPPA if kappa is None else kappa,
                gravitational_constant=(
                    MB21333_GRAVITATIONAL_CONSTANT
                    if gravitational_constant is None
                    else gravitational_constant
                ),
                days_per_year=(
                    MB21333_DAYS_PER_YEAR
                    if days_per_year is None
                    else days_per_year
                ),
                theta_coordinate_order=(
                    _THETA_ORDER
                    if theta_coordinate_order is None
                    else theta_coordinate_order
                ),
                gapmoe_coordinate_order=(
                    _GAPMOE_CIRCULAR_ORDER
                    if gapmoe_coordinate_order is None
                    else gapmoe_coordinate_order
                ),
                lom_reference_epoch=chart.lom_reference_epoch,
            )
        if not isinstance(config, CircularOrbitAdapterConfig):
            raise TypeError("config must be a CircularOrbitAdapterConfig")
        self.chart = chart
        self.config = config
        self._theta_permutation = _permutation(
            config.theta_coordinate_order, _THETA_ORDER, "theta_coordinate_order"
        )
        self._gapmoe_permutation = _permutation(
            config.gapmoe_coordinate_order,
            _GAPMOE_CIRCULAR_ORDER,
            "gapmoe_coordinate_order",
        )
        # The fixed-shape derivative is compiled once and reused.  It is the
        # physical-map analogue of the chart's cached old-wrt-new Jacobian.
        self._gamma_jacobian_fn = jax.jit(
            jax.jacfwd(self._gamma_from_old_unchecked, argnums=0)
        )
        self._gamma_jacobian_safe_fn = jax.jit(
            jax.jacfwd(self._gamma_from_old_safe, argnums=0)
        )

    kind = "circular"
    physical_output_names = ("g1", "g2", "g3")

    @property
    def sampler_coordinate_names(self):
        """Named old-chart block supplied by the model's raw priors."""

        return tuple(self.chart.old_coordinate_order)

    @property
    def coordinate_names(self):
        """Actual sampler coordinates emitted by the velocity chart."""

        return tuple(self.chart.coordinate_order)

    @property
    def context_requirements(self):
        return tuple(
            self.config.theta_coordinate_order
            + (self.config.theta_star_name, self.config.pi_en_name, self.config.pi_ee_name)
        )

    @property
    def lom_reference_epoch(self):
        return (
            self.config.lom_reference_epoch
            if self.config.lom_reference_epoch is not None
            else self.chart.lom_reference_epoch
        )

    def _theta_canonical(self, theta):
        theta = _as_float_array(theta)
        if theta.shape[-1:] != (len(_THETA_ORDER),):
            raise ValueError("theta must have a final dimension of length seven")
        return theta[..., jnp.asarray(self._theta_permutation, dtype=jnp.int32)]

    def _old_to_raw(self, old_coordinates):
        old_canonical = self.chart._canonical(
            old_coordinates, self.chart._old_permutation
        )
        ratios = self.chart.ratios_from_old(old_coordinates)
        raw_ds = (
            jnp.asarray(self.config.ds_raw_center, dtype=old_canonical.dtype)
            + jnp.asarray(self.config.ds_raw_scale, dtype=old_canonical.dtype)
            * old_canonical[..., 0]
        )
        return jnp.concatenate((raw_ds[..., None], ratios), axis=-1)

    def _gamma_from_old_unchecked(
        self, old_coordinates, theta, theta_star, pi_en, pi_ee
    ):
        raw = self._old_to_raw(old_coordinates)
        theta = self._theta_canonical(theta)
        return _gamma_from_raw_with_config(
            raw,
            theta,
            theta_star,
            pi_en,
            pi_ee,
            self.config,
            self.chart.gamma3_branch,
            safe=False,
        )

    def _gamma_from_old_safe(self, old_coordinates, theta, theta_star, pi_en, pi_ee):
        raw = self._old_to_raw(old_coordinates)
        theta = self._theta_canonical(theta)
        return _gamma_from_raw_with_config(
            raw,
            theta,
            theta_star,
            pi_en,
            pi_ee,
            self.config,
            self.chart.gamma3_branch,
            safe=True,
        )

    def gamma_from_old(
        self, old_coordinates, theta, theta_star, pi_en, pi_ee, *, safe: bool = False
    ):
        """Map old sampler orbit coordinates to physical ``(g1,g2,g3)``."""

        fn = self._gamma_from_old_safe if safe else self._gamma_from_old_unchecked
        return fn(old_coordinates, theta, theta_star, pi_en, pi_ee)

    def gamma_from_new(
        self, coordinates, theta, theta_star, pi_en, pi_ee, *, safe: bool = False
    ):
        """Map velocity-stereographic sampler coordinates to physical gamma."""

        return self.gamma_from_old(
            self.chart.forward(coordinates),
            theta,
            theta_star,
            pi_en,
            pi_ee,
            safe=safe,
        )

    def gamma_jacobian_from_old(
        self, old_coordinates, theta, theta_star, pi_en, pi_ee, *, safe: bool = False
    ):
        """Return ``d gamma / d(old sampler coordinates)``."""

        fn = self._gamma_jacobian_safe_fn if safe else self._gamma_jacobian_fn
        return fn(old_coordinates, theta, theta_star, pi_en, pi_ee)

    def log_abs_det_gamma_wrt_old(
        self, old_coordinates, theta, theta_star, pi_en, pi_ee, *, safe: bool = False
    ):
        """Return ``log|det d gamma / d(old coordinates)|``.

        This includes the configured old-ratio and raw-DS affine scales.  It
        does *not* include the chart Jacobian or gapmoe's physical LC-to-model
        Jacobian.
        """

        sign, logdet = jnp.linalg.slogdet(
            self.gamma_jacobian_from_old(
                old_coordinates,
                theta,
                theta_star,
                pi_en,
                pi_ee,
                safe=safe,
            )
        )
        valid = (sign != 0.0) & jnp.isfinite(logdet)
        return jnp.where(valid, logdet, -jnp.inf)

    def log_abs_det_gamma_wrt_new(
        self, coordinates, theta, theta_star, pi_en, pi_ee, *, safe: bool = False
    ):
        """Return the composed chart-plus-gamma determinant exactly once."""

        old = self.chart.forward(coordinates)
        return self.log_abs_det_gamma_wrt_old(
            old,
            theta,
            theta_star,
            pi_en,
            pi_ee,
            safe=safe,
        ) + self.chart.log_abs_det_jacobian(coordinates)

    def log_abs_det_orbit_wrt_raw(
        self, old_coordinates, theta, theta_star, pi_en, pi_ee, *, safe=False
    ):
        """Common-contract alias for the old-block orbit Jacobian."""

        return self.log_abs_det_gamma_wrt_old(
            old_coordinates, theta, theta_star, pi_en, pi_ee, safe=safe
        )

    def hmc_to_circular_log_abs_det_jacobian(
        self,
        old_coordinates,
        theta,
        theta_star,
        pi_en,
        pi_ee,
        lens_coordinate_scales,
        pi_scales,
        *,
        safe: bool = False,
    ):
        """Add old HMC lens/parallax scales to the adapter gamma determinant."""

        theta = self._theta_canonical(theta)
        gamma_logdet = self.log_abs_det_gamma_wrt_old(
            old_coordinates,
            theta,
            theta_star,
            pi_en,
            pi_ee,
            safe=safe,
        )
        return hmc_to_circular_log_abs_det_jacobian(
            theta,
            lens_coordinate_scales,
            pi_scales,
            gamma_logdet,
            rho_max=self.config.rho_max,
        )

    def gapmoe_coordinates(self, theta, pi_en, pi_ee, gamma):
        """Pack values in gapmoe's circular light-curve order.

        The returned vector contains ``(t0,tE,u0,rho,q,s,alpha,piEN,piEE,
        g1,g2,g3)`` by default.  It is an interface vector, not a sampler
        vector; the gapmoe parameter type remains responsible for mapping it
        to ``(ML,DL,DS,mu_N,mu_E)`` and its own Jacobian.
        """

        theta = self._theta_canonical(theta)
        gamma = _as_float_array(gamma)
        if gamma.shape[-1:] != (3,):
            raise ValueError("gamma must have a final dimension of length three")
        rho = jnp.asarray(self.config.rho_max, dtype=theta.dtype) * jax.nn.sigmoid(
            theta[..., 5]
        )
        values = [
            theta[..., 0],
            jnp.exp(theta[..., 1]),
            theta[..., 2],
            rho,
            jnp.exp(theta[..., 3]),
            jnp.exp(theta[..., 4]),
            theta[..., 6],
            _as_float_array(pi_en),
            _as_float_array(pi_ee),
            gamma[..., 0],
            gamma[..., 1],
            gamma[..., 2],
        ]
        values = jnp.broadcast_arrays(*values)
        canonical = jnp.stack(values, axis=-1)
        return _restore_permutation(canonical, self._gapmoe_permutation)

    @staticmethod
    def map_to_physical(state, physical_mapper, context):
        """Delegate the gapmoe LC-to-physical map without owning its Jacobian.

        ``physical_mapper`` may be a callable accepting ``(lc, context)`` or a
        gapmoe-like object exposing ``to_physical``.  The returned value is
        intentionally unmodified; callers that need a density must request
        the provider's corresponding physical Jacobian separately.
        """

        if not isinstance(state, CircularOrbitState):
            raise TypeError("state must be a CircularOrbitState")
        mapper = getattr(physical_mapper, "to_physical", physical_mapper)
        if not callable(mapper):
            raise TypeError("physical_mapper must be callable or expose to_physical")
        return mapper(state.gapmoe_coordinates, context)

    def decode_old(
        self, old_coordinates, theta, theta_star, pi_en, pi_ee, *, safe: bool = False
    ) -> CircularOrbitState:
        """Decode an old sampler block and expose all physical intermediates."""

        old_coordinates = _as_float_array(old_coordinates)
        theta = self._theta_canonical(theta)
        raw = self._old_to_raw(old_coordinates)
        ds, rho, theta_e, pi_e, ml, orbital_scale, rate_squared = (
            _scale_squared_with_config(
                raw,
                theta,
                theta_star,
                pi_en,
                pi_ee,
                self.config,
                safe=safe,
            )
        )
        gamma = self.gamma_from_old(
            old_coordinates,
            theta,
            theta_star,
            pi_en,
            pi_ee,
            safe=safe,
        )
        jacobian = self.gamma_jacobian_from_old(
            old_coordinates,
            theta,
            theta_star,
            pi_en,
            pi_ee,
            safe=safe,
        )
        sign, logdet = jnp.linalg.slogdet(jacobian)
        pi_e_input = jnp.hypot(pi_en, pi_ee)
        valid_context = (
            jnp.isfinite(pi_e_input)
            & (pi_e_input > jnp.finfo(jnp.asarray(pi_e_input).dtype).tiny)
            & jnp.isfinite(theta_star)
            & (jnp.asarray(theta_star) > 0.0)
        )
        valid = (sign != 0.0) & jnp.isfinite(logdet) & valid_context
        logdet = jnp.where(valid, logdet, -jnp.inf)
        return CircularOrbitState(
            raw,
            ds,
            rho,
            _as_float_array(theta_star),
            theta_e,
            pi_e,
            ml,
            orbital_scale,
            rate_squared,
            gamma,
            self.gapmoe_coordinates(theta, pi_en, pi_ee, gamma),
            sign,
            logdet,
        )

    def decode_new(
        self, coordinates, theta, theta_star, pi_en, pi_ee, *, safe: bool = False
    ) -> CircularOrbitState:
        """Decode velocity-chart coordinates into physical/interface values."""

        return self.decode_old(
            self.chart.forward(coordinates),
            theta,
            theta_star,
            pi_en,
            pi_ee,
            safe=safe,
        )

    def decode(self, raw_coordinates, context: Mapping[str, Any], *, safe: bool = False):
        """Decode the common adapter contract in the old-chart domain.

        ``raw_coordinates`` are ordered by :attr:`sampler_coordinate_names`;
        the velocity chart Jacobian is owned by the parameterization block that
        produced this old block.  The returned mapping contains the physical
        orbit values and the old-block gamma Jacobian.
        """

        if not isinstance(context, Mapping):
            raise TypeError("orbit adapter context must be a mapping")
        theta = _theta_from_named_values(context, self.config)
        state = self.decode_old(
            raw_coordinates,
            theta,
            context[self.config.theta_star_name],
            context[self.config.pi_en_name],
            context[self.config.pi_ee_name],
            safe=safe,
        )
        return {
            "g1": state.gamma[..., 0],
            "g2": state.gamma[..., 1],
            "g3": state.gamma[..., 2],
        }, state.log_abs_det_gamma_wrt_old

    def decode_values(self, values: Mapping[str, Any], *, safe: bool = False):
        """Decode named model values for ``ParameterizationPlan``."""

        raw = jnp.stack(
            [jnp.asarray(values[name]) for name in self.sampler_coordinate_names],
            axis=-1,
        )
        return self.decode(raw, values, safe=safe)

    def encode(self, values: Mapping[str, Any]):
        """Return the old-chart block from named raw values.

        Physical ``g`` values are context-dependent and intentionally are not
        inverted here; :meth:`ParameterizationPlan.encode` operates on the raw
        sampled block, which is the only unambiguous inverse at this boundary.
        """

        missing = [name for name in self.sampler_coordinate_names if name not in values]
        if missing:
            raise ValueError(
                "circular adapter encode requires raw coordinates: "
                + ", ".join(missing)
            )
        return np.asarray([float(values[name]) for name in self.sampler_coordinate_names])

    def compose_new_target(self, physical_target: Callable[[CircularOrbitState], Any]):
        """Build a target hook with chart and gamma Jacobians added once.

        ``physical_target`` receives the complete decoded state and must own
        only the physical likelihood/prior and any gapmoe LC-to-physical
        Jacobian.  The returned target adds the chart old-wrt-new term and the
        adapter's gamma-wrt-old term; it never adds a theta-star scatter term.
        """

        if not callable(physical_target):
            raise TypeError("physical_target must be callable")

        def new_target(coordinates, theta, theta_star, pi_en, pi_ee):
            state = self.decode_new(coordinates, theta, theta_star, pi_en, pi_ee)
            return (
                jnp.asarray(physical_target(state))
                + state.log_abs_det_gamma_wrt_old
                + self.chart.log_abs_det_jacobian(coordinates)
            )

        new_target.__name__ = "circular_orbit_physical_target"
        return new_target

    @staticmethod
    def theta_star_from_log_scatter(log_center, log_sigma, standard_normal):
        """Apply a caller-owned log-normal theta-star scatter draw."""

        return jnp.exp(
            _as_float_array(log_center)
            + _as_float_array(standard_normal) * _as_float_array(log_sigma)
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "sampler_coordinate_names": list(self.sampler_coordinate_names),
            "coordinate_names": list(self.coordinate_names),
            "physical_output_names": list(self.physical_output_names),
            "context_requirements": list(self.context_requirements),
            "adapter_type": "circular_physical_adapter",
            "chart": self.chart.metadata(),
            "configuration": self.config.metadata(),
            "gamma3_branch": self.chart.gamma3_branch,
            "theta_star": {
                "input": "realized_theta_star_mas",
                "scatter_owner": "caller/model",
                "deterministic_flux_relation": False,
            },
            "gapmoe_interface": {
                "coordinate_order": list(self.config.gapmoe_coordinate_order),
                "physical_mapper_owner": "gapmoe",
                "adapter_hook": "map_to_physical",
                "physical_jacobian_included": False,
            },
            "jacobian_convention": "log|det d(gamma)/d(old_coordinates)|",
            "hmc_complementary_jacobian": {
                "available": True,
                "function": "hmc_to_circular_log_abs_det_jacobian",
                "theta_star_included": False,
                "gapmoe_physical_jacobian_included": False,
            },
            "chart_jacobian_added_by_compose_new_target": True,
            "ds_physical_jacobian_included": False,
            "orbit_jacobian_owner": "circular_orbit_physical_adapter",
            "raw_coordinate_prior_owner": "model",
            "provenance": self.chart.metadata()["provenance"],
        }


@dataclass(frozen=True)
class KeplerOrbitAdapterConfig:
    """Configuration for the independent eccentricity-vector LOM chart.

    The chart's canonical raw block is ``(DS_raw, q1, q2, a1, a2)``.  ``q1``
    and ``q2`` are the instantaneous circular-rate coordinates from the
    MB21333 q chart.  The last two entries are unconstrained coordinates whose
    interpretation is selected explicitly by ``eccentricity_mode``.

    ``thermal`` keeps the historical map ``e_vec = a *
    sqrt(-expm1(-|a|²/2)/|a|²)``; its natural Cartesian coordinate is
    ``e(cos omega, sin omega)``.  ``uniform_e`` uses the historical radial
    map ``|e| = 1-exp(-|a|²/2)`` and exposes the corresponding natural
    ``sqrt(e) (cos omega, sin omega)`` coordinate.  ``rayleigh``/``direct``
    use a smooth ``tanh`` disk map for a direct Cartesian eccentricity vector;
    the normal raw prior is owned by the model, not by this adapter.
    """

    ds_config: DSRawConfig = field(
        default_factory=lambda: DSRawConfig("logit", 0.1, 15.9)
    )
    rho_max: float = MB21333_RHO_MAX
    kappa: float = MB21333_KAPPA
    gravitational_constant: float = MB21333_GRAVITATIONAL_CONSTANT
    days_per_year: float = MB21333_DAYS_PER_YEAR
    gamma3_branch: int | str = 1
    eccentricity_mode: str = "thermal"
    eccentricity_scale: float = 0.2
    theta_coordinate_order: tuple[str, ...] = _THETA_ORDER
    coordinate_order: tuple[str, ...] = (
        "DS_raw", "q1", "q2", "a1", "a2"
    )
    gapmoe_coordinate_order: tuple[str, ...] = _GAPMOE_KEPLER_ORDER
    theta_star_name: str = "theta_star"
    pi_en_name: str = "piEN"
    pi_ee_name: str = "piEE"
    lom_reference_epoch: float | None = None

    def __post_init__(self):
        if not isinstance(self.ds_config, DSRawConfig):
            raise TypeError("ds_config must be a DSRawConfig")
        for name in ("rho_max", "kappa", "gravitational_constant", "days_per_year"):
            object.__setattr__(self, name, _positive_scalar(getattr(self, name), name))
        object.__setattr__(self, "gamma3_branch", _branch_sign(self.gamma3_branch))
        mode = str(self.eccentricity_mode).lower()
        if mode not in {"thermal", "uniform_e", "rayleigh", "direct"}:
            raise ValueError(
                "eccentricity_mode must be 'thermal', 'uniform_e', 'rayleigh', or 'direct'"
            )
        object.__setattr__(self, "eccentricity_mode", mode)
        object.__setattr__(
            self,
            "eccentricity_scale",
            _positive_scalar(self.eccentricity_scale, "eccentricity_scale"),
        )
        _permutation(self.theta_coordinate_order, _THETA_ORDER, "theta_coordinate_order")
        _permutation(self.coordinate_order, ("DS_raw", "q1", "q2", "a1", "a2"), "coordinate_order")
        _permutation(self.gapmoe_coordinate_order, _GAPMOE_KEPLER_ORDER, "gapmoe_coordinate_order")
        object.__setattr__(self, "theta_coordinate_order", tuple(self.theta_coordinate_order))
        object.__setattr__(self, "coordinate_order", tuple(self.coordinate_order))
        object.__setattr__(self, "gapmoe_coordinate_order", tuple(self.gapmoe_coordinate_order))
        for name in ("theta_star_name", "pi_en_name", "pi_ee_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if self.lom_reference_epoch is not None:
            object.__setattr__(
                self, "lom_reference_epoch",
                _finite_scalar(self.lom_reference_epoch, "lom_reference_epoch"),
            )

    def metadata(self):
        return {
            "ds": self.ds_config.metadata(),
            "rho_max": self.rho_max,
            "kappa": self.kappa,
            "gravitational_constant": self.gravitational_constant,
            "days_per_year": self.days_per_year,
            "gamma3_branch": self.gamma3_branch,
            "eccentricity_mode": self.eccentricity_mode,
            "eccentricity_scale": self.eccentricity_scale,
            "eccentricity_coordinate_convention": (
                "sqrt(e)*(cos(omega),sin(omega))" if self.eccentricity_mode == "uniform_e"
                else "e*(cos(omega),sin(omega))" if self.eccentricity_mode == "thermal"
                else "direct_cartesian_disk"
            ),
            "theta_coordinate_order": list(self.theta_coordinate_order),
            "coordinate_order": list(self.coordinate_order),
            "gapmoe_coordinate_order": list(self.gapmoe_coordinate_order),
            "theta_star_name": self.theta_star_name,
            "pi_en_name": self.pi_en_name,
            "pi_ee_name": self.pi_ee_name,
            "lom_reference_epoch": self.lom_reference_epoch,
        }


class KeplerOrbitState(NamedTuple):
    """Differentiable output of :class:`KeplerOrbitPhysicalAdapter`."""

    orbit_raw: Any
    ds: Any
    rho: Any
    theta_star: Any
    theta_e: Any
    pi_e: Any
    ml: Any
    orbital_scale: Any
    rate_squared: Any
    gamma: Any
    lom_szs: Any
    lom_ar: Any
    gapmoe_coordinates: Any
    eccentricity_vector: Any
    eccentricity_coordinates: Any
    eccentricity_magnitude: Any
    r0: Any
    v0: Any
    gm: Any
    gamma_jacobian_sign: Any
    log_abs_det_orbit_wrt_raw: Any


def _kepler_eccentricity_coordinates(a1, a2, *, mode="thermal", scale=0.2):
    """Return ``(e_vec, natural_coordinates)`` with a regular origin.

    The two natural conventions requested by the ecosystem are explicit:
    thermal uses the Cartesian eccentricity vector ``e(cosω,sinω)``; the
    uniform-in-e mode uses ``sqrt(e)(cosω,sinω)`` and reconstructs the physical
    vector by multiplying that coordinate by its norm.  Both maps remain in
    the open unit disk for every finite raw input.
    """

    a1 = _as_float_array(a1)
    a2 = _as_float_array(a2)
    mode = str(mode).lower()
    raw = jnp.stack((a1, a2), axis=-1)
    r2 = jnp.sum(raw * raw, axis=-1)
    safe_r2 = jnp.where(r2 > 0.0, r2, jnp.ones_like(r2))
    r = jnp.sqrt(safe_r2)
    if mode == "thermal":
        # With iid standard-normal ``a`` coordinates this is the historical
        # thermal map: |e|^2 is uniform, hence p(|e|)=2|e|.  The safe
        # denominator keeps the exact origin finite and also works for
        # batched values under JAX tracing.
        factor_ratio = jnp.where(
            r2 > 1e-12,
            -jnp.expm1(-0.5 * r2) / safe_r2,
            jnp.asarray(0.5, dtype=raw.dtype),
        )
        factor = jnp.sqrt(factor_ratio)
        e_vec = raw * factor[..., None]
        natural = e_vec
    elif mode == "uniform_e":
        # The old chart's uniform-e radial CDF is F(e)=e, so a standard
        # normal raw radius maps to e=1-exp(-r^2/2).  The physical vector is
        # ``e(cos omega,sin omega)``; its natural sampling coordinates are
        # recovered below as ``sqrt(e)(cos omega,sin omega)``.
        safe_r = jnp.where(r2 > 1e-12, r, jnp.ones_like(r))
        radial_e = jnp.where(
            r2 > 1e-12,
            -jnp.expm1(-0.5 * r2),
            jnp.zeros_like(r2),
        )
        e_vec = raw * (radial_e / safe_r)[..., None]
        natural = e_vec
    else:
        scaled = raw * jnp.asarray(scale, dtype=raw.dtype)
        scaled_r2 = jnp.sum(scaled * scaled, axis=-1)
        safe_scaled_r = jnp.sqrt(
            jnp.where(scaled_r2 > 0.0, scaled_r2, jnp.ones_like(scaled_r2))
        )
        factor = jnp.where(
            scaled_r2 > 1e-16,
            jnp.tanh(safe_scaled_r) / safe_scaled_r,
            jnp.ones_like(safe_scaled_r),
        )
        e_vec = scaled * factor[..., None]
        natural = e_vec
    e_norm2 = jnp.sum(e_vec * e_vec, axis=-1)
    safe_e_mag = jnp.sqrt(jnp.where(e_norm2 > 0.0, e_norm2, jnp.ones_like(e_norm2)))
    upper = jnp.asarray(1.0, dtype=raw.dtype) - jnp.finfo(raw.dtype).eps
    clip_scale = jnp.where(e_norm2 >= upper**2, upper / safe_e_mag, jnp.ones_like(safe_e_mag))
    e_vec = e_vec * clip_scale[..., None]
    if mode == "uniform_e":
        # Explicitly expose the requested Cartesian natural coordinates.  At
        # e=0 the angle is undefined; zero is the finite representative and
        # the physical map/Jacobian remains finite there.
        e_mag = jnp.sqrt(jnp.sum(e_vec * e_vec, axis=-1))
        safe_e_mag = jnp.where(e_mag > 0.0, e_mag, jnp.ones_like(e_mag))
        natural = e_vec / jnp.sqrt(safe_e_mag)[..., None]
    return e_vec, natural


def kepler_eccentricity_vector(a1, a2, *, mode="thermal", scale=0.2):
    """Public functional eccentricity-vector map used by the Kepler chart."""

    return _kepler_eccentricity_coordinates(a1, a2, mode=mode, scale=scale)[0]


def _scale_squared_kepler(orbit_raw, theta, theta_star, pi_en, pi_ee, config, *, safe=False):
    orbit_raw = _as_float_array(orbit_raw)
    theta = _as_float_array(theta)
    theta_star = _as_float_array(theta_star)
    pi_en = _as_float_array(pi_en)
    pi_ee = _as_float_array(pi_ee)
    dtype = jnp.result_type(orbit_raw.dtype, theta.dtype, theta_star.dtype, pi_en.dtype, pi_ee.dtype)
    orbit_raw, theta = orbit_raw.astype(dtype), theta.astype(dtype)
    theta_star, pi_en, pi_ee = theta_star.astype(dtype), pi_en.astype(dtype), pi_ee.astype(dtype)
    ds = config.ds_config.forward(orbit_raw[..., 0])
    rho = jnp.asarray(config.rho_max, dtype=dtype) * jax.nn.sigmoid(theta[..., 5])
    rho = jnp.maximum(rho, jnp.finfo(dtype).tiny) if safe else rho
    theta_e = theta_star / rho
    pi_e = jnp.hypot(pi_en, pi_ee)
    pi_e = jnp.maximum(pi_e, jnp.finfo(dtype).tiny) if safe else pi_e
    ml = theta_e / jnp.asarray(config.kappa, dtype=dtype) / pi_e
    orbital_scale = pi_e + 1.0 / (ds * theta_e)
    rate_squared = (
        orbital_scale**3 * ml * jnp.asarray(config.gravitational_constant, dtype=dtype)
        / jnp.exp(theta[..., 4]) ** 3
    )
    if safe:
        rate_squared = jnp.maximum(rate_squared, jnp.finfo(dtype).tiny)
    return ds, rho, theta_e, pi_e, ml, orbital_scale, rate_squared


def _gamma_from_q_with_config(orbit_raw, theta, theta_star, pi_en, pi_ee, config, *, safe=False):
    _, _, _, _, _, _, rate_squared = _scale_squared_kepler(
        orbit_raw, theta, theta_star, pi_en, pi_ee, config, safe=safe
    )
    omega0 = jnp.sqrt(rate_squared)
    if safe:
        omega0 = jnp.maximum(omega0, jnp.finfo(omega0.dtype).tiny)
    q1, q2 = orbit_raw[..., 1], orbit_raw[..., 2]
    x = -q1 / omega0
    y = q2 / omega0
    log_cosh_x = jnp.logaddexp(x, -x) - jnp.log(jnp.asarray(2.0, dtype=x.dtype))
    log_cosh_y = jnp.logaddexp(y, -y) - jnp.log(jnp.asarray(2.0, dtype=y.dtype))
    sech_x = jnp.exp(-log_cosh_x)
    sech_y = jnp.exp(-log_cosh_y)
    omega = omega0 * jnp.exp(-0.5 * log_cosh_x)
    gamma = omega[..., None] * jnp.stack(
        (-sech_y * jnp.tanh(x), jnp.tanh(y), sech_y * sech_x), axis=-1
    )
    return jnp.asarray(config.gamma3_branch, dtype=gamma.dtype) * gamma


def circular_gamma_from_q(
    orbit_raw,
    theta,
    theta_star,
    pi_en,
    pi_ee,
    *,
    ds_config=None,
    rho_max=MB21333_RHO_MAX,
    kappa=MB21333_KAPPA,
    gravitational_constant=MB21333_GRAVITATIONAL_CONSTANT,
    gamma3_branch=1,
    safe=False,
):
    """Functional MB21333 q-chart map used by the Kepler ``e=0`` limit."""

    config = KeplerOrbitAdapterConfig(
        ds_config=ds_config or DSRawConfig("logit", 0.1, 15.9),
        rho_max=rho_max,
        kappa=kappa,
        gravitational_constant=gravitational_constant,
        gamma3_branch=gamma3_branch,
    )
    raw = _as_float_array(orbit_raw)
    if raw.shape[-1:] != (3,):
        raise ValueError("q-chart orbit_raw must have a final dimension of length three")
    return _gamma_from_q_with_config(
        jnp.pad(raw, ((0, 0),) * (raw.ndim - 1) + ((0, 2),)),
        theta,
        theta_star,
        pi_en,
        pi_ee,
        config,
        safe=safe,
    )


def _kepler_circular_state_with_config(orbit_raw, theta, theta_star, pi_en, pi_ee, config, *, safe=False):
    ds, _, _, _, _, _, rate_squared = _scale_squared_kepler(
        orbit_raw, theta, theta_star, pi_en, pi_ee, config, safe=safe
    )
    omega0 = jnp.sqrt(rate_squared)
    if safe:
        omega0 = jnp.maximum(omega0, jnp.finfo(omega0.dtype).tiny)
    q1 = orbit_raw[..., 1]
    x = -q1 / omega0
    gamma_c = _gamma_from_q_with_config(
        orbit_raw, theta, theta_star, pi_en, pi_ee, config, safe=safe
    )
    s0 = jnp.exp(theta[..., 4])
    alpha0 = theta[..., 6]
    cosh_x = jnp.exp(jnp.logaddexp(x, -x) - jnp.log(jnp.asarray(2.0, dtype=x.dtype)))
    s_z = s0 * jnp.sinh(x)
    r0 = jnp.stack((s0 * jnp.cos(alpha0), s0 * jnp.sin(alpha0), s_z), axis=-1)
    ca, sa = jnp.cos(alpha0), jnp.sin(alpha0)
    v0_circ = s0[..., None] * jnp.stack(
        (gamma_c[..., 0] * ca - gamma_c[..., 1] * sa,
         gamma_c[..., 0] * sa + gamma_c[..., 1] * ca,
         gamma_c[..., 2]),
        axis=-1,
    )
    gm = rate_squared * s0**3
    r0m = s0 * cosh_x
    return ds, rate_squared, gm, s0, alpha0, x, r0, r0m, v0_circ


def _kepler_natural5_with_config(orbit_raw, theta, theta_star, pi_en, pi_ee, config, *, safe=False):
    e_vec, _natural = _kepler_eccentricity_coordinates(
        orbit_raw[..., 3], orbit_raw[..., 4],
        mode=config.eccentricity_mode, scale=config.eccentricity_scale,
    )
    e1, e2 = e_vec[..., 0], e_vec[..., 1]
    (_, _, gm, s0, _, x, r0, r0m, v0_circ) = _kepler_circular_state_with_config(
        orbit_raw, theta, theta_star, pi_en, pi_ee, config, safe=safe
    )
    r_hat = r0 / jnp.maximum(r0m, jnp.finfo(r0m.dtype).tiny)[..., None]
    t_raw = v0_circ - jnp.sum(v0_circ * r_hat, axis=-1)[..., None] * r_hat
    t_norm = jnp.sqrt(jnp.sum(t_raw * t_raw, axis=-1))
    t_hat = t_raw / jnp.maximum(t_norm, jnp.finfo(t_norm.dtype).tiny)[..., None]
    one_plus_e1 = 1.0 + e1
    speed = jnp.sqrt(gm / (jnp.maximum(r0m, jnp.finfo(r0m.dtype).tiny) * one_plus_e1))
    v0 = speed[..., None] * (one_plus_e1[..., None] * t_hat - e2[..., None] * r_hat)
    w1 = jnp.sum(r0[..., :2] * v0[..., :2], axis=-1) / s0**2
    w2 = (r0[..., 0] * v0[..., 1] - r0[..., 1] * v0[..., 0]) / s0**2
    w3 = v0[..., 2] / s0
    szs = jnp.sinh(x)
    denom = 1.0 - e1**2 - e2**2
    if safe:
        denom = jnp.maximum(denom, jnp.finfo(denom.dtype).tiny)
    ar = (1.0 + e1) / denom
    return jnp.stack((w1, w2, w3, szs, ar), axis=-1), e_vec, _natural, r0, v0, gm


class KeplerOrbitPhysicalAdapter:
    """Decode the MB21333 eccentricity-vector LOM chart.

    The adapter owns only the raw-orbit to natural gapmoe orbit block
    ``(g1,g2,g3,lom_szs,lom_ar)`` and its exact five-dimensional Jacobian.
    The downstream LC-to-Galactic map is provided separately by
    :class:`KeplerGalacticPhysicalAdapter`, so this chart can also be used
    without a Galactic prior.
    """

    name = "kepler_orbit_physical_adapter"
    kind = "kepler"
    physical_output_names = ("g1", "g2", "g3", "lom_szs", "lom_ar")

    def __init__(self, *, config: KeplerOrbitAdapterConfig | None = None, **overrides):
        if config is not None and overrides:
            raise TypeError("config cannot be combined with adapter configuration overrides")
        config = config or KeplerOrbitAdapterConfig(**overrides)
        if not isinstance(config, KeplerOrbitAdapterConfig):
            raise TypeError("config must be a KeplerOrbitAdapterConfig")
        self.config = config
        self._raw_permutation = _permutation(
            config.coordinate_order, ("DS_raw", "q1", "q2", "a1", "a2"), "coordinate_order"
        )
        self._theta_permutation = _permutation(
            config.theta_coordinate_order, _THETA_ORDER, "theta_coordinate_order"
        )
        self._jacobian_fn = jax.jit(jax.jacfwd(self._natural5_from_raw, argnums=0))
        self._safe_jacobian_fn = jax.jit(jax.jacfwd(self._natural5_from_raw_safe, argnums=0))
        self._provenance = _runtime_provenance()

    @property
    def sampler_coordinate_names(self):
        return tuple(self.config.coordinate_order)

    @property
    def coordinate_names(self):
        return tuple(f"z_{name}" for name in self.config.coordinate_order)

    @property
    def context_requirements(self):
        return tuple(
            _PHYSICAL_THETA_ORDER
            + (self.config.theta_star_name, self.config.pi_en_name, self.config.pi_ee_name)
        )

    @property
    def lom_reference_epoch(self):
        return self.config.lom_reference_epoch

    def _raw_canonical(self, raw):
        return _canonical_named(
            raw, self.config.coordinate_order,
            ("DS_raw", "q1", "q2", "a1", "a2"), "coordinate_order"
        )

    def _theta(self, values):
        return _theta_from_named_values(values, self.config)

    def _natural5_from_raw(self, raw, theta, theta_star, pi_en, pi_ee):
        raw = self._raw_canonical(raw)
        theta = theta[..., jnp.asarray(self._theta_permutation, dtype=jnp.int32)]
        return _kepler_natural5_with_config(
            raw, theta, theta_star, pi_en, pi_ee, self.config, safe=False
        )[0]

    def _natural5_from_raw_safe(self, raw, theta, theta_star, pi_en, pi_ee):
        raw = self._raw_canonical(raw)
        theta = theta[..., jnp.asarray(self._theta_permutation, dtype=jnp.int32)]
        return _kepler_natural5_with_config(
            raw, theta, theta_star, pi_en, pi_ee, self.config, safe=True
        )[0]

    def jacobian_from_raw(self, raw, theta, theta_star, pi_en, pi_ee, *, safe=False):
        """Return ``d(g1,g2,g3,lom_szs,lom_ar)/d(raw orbit)``."""

        fn = self._safe_jacobian_fn if safe else self._jacobian_fn
        return fn(raw, theta, theta_star, pi_en, pi_ee)

    def log_abs_det_orbit_wrt_raw(
        self, raw, theta, theta_star, pi_en, pi_ee, *, safe=False
    ):
        """Return the adapter-owned orbit-block log absolute determinant."""

        sign, logdet = jnp.linalg.slogdet(
            self.jacobian_from_raw(raw, theta, theta_star, pi_en, pi_ee, safe=safe)
        )
        return jnp.where((sign != 0.0) & jnp.isfinite(logdet), logdet, -jnp.inf)

    def decode_raw(self, raw, theta, theta_star, pi_en, pi_ee, *, safe=False):
        raw = _as_float_array(raw)
        if raw.shape[-1:] != (5,):
            raise ValueError("Kepler orbit raw coordinates must have a final dimension of length five")
        raw_canonical = self._raw_canonical(raw)
        theta = _as_float_array(theta)
        theta_canonical = theta[..., jnp.asarray(self._theta_permutation, dtype=jnp.int32)]
        ds, rho, theta_e, pi_e, ml, orbital_scale, rate_squared = _scale_squared_kepler(
            raw_canonical, theta_canonical, theta_star, pi_en, pi_ee, self.config, safe=safe
        )
        natural5, e_vec, natural, r0, v0, gm = _kepler_natural5_with_config(
            raw_canonical, theta_canonical, theta_star, pi_en, pi_ee, self.config, safe=safe
        )
        jacobian = self.jacobian_from_raw(raw, theta, theta_star, pi_en, pi_ee, safe=safe)
        sign, logdet = jnp.linalg.slogdet(jacobian)
        pi_e_input = jnp.hypot(pi_en, pi_ee)
        valid_context = (
            jnp.isfinite(pi_e_input)
            & (pi_e_input > jnp.finfo(jnp.asarray(pi_e_input).dtype).tiny)
            & jnp.isfinite(theta_star)
            & (jnp.asarray(theta_star) > 0.0)
        )
        valid = (
            (sign != 0.0)
            & jnp.all(jnp.isfinite(natural5))
            & jnp.all(jnp.isfinite(e_vec))
            & (jnp.sum(e_vec * e_vec, axis=-1) < 1.0)
            & jnp.isfinite(logdet)
            & valid_context
        )
        logdet = jnp.where(valid, logdet, -jnp.inf)
        e_mag = jnp.sqrt(jnp.sum(e_vec * e_vec, axis=-1))
        gamma = natural5[..., :3]
        gapmoe = _restore_named(
            jnp.concatenate(
                (
                    theta_canonical[..., 0, None],
                    jnp.exp(theta_canonical[..., 1, None]),
                    theta_canonical[..., 2, None],
                    rho[..., None],
                    jnp.exp(theta_canonical[..., 3, None]),
                    jnp.exp(theta_canonical[..., 4, None]),
                    theta_canonical[..., 6, None],
                    jnp.asarray(pi_en)[..., None],
                    jnp.asarray(pi_ee)[..., None],
                    gamma,
                    natural5[..., 3:],
                ), axis=-1,
            ),
            self.config.gapmoe_coordinate_order,
            _GAPMOE_KEPLER_ORDER,
        )
        return KeplerOrbitState(
            raw_canonical, ds, rho, _as_float_array(theta_star), theta_e, pi_e,
            ml, orbital_scale, rate_squared, gamma, natural5[..., 3], natural5[..., 4],
            gapmoe, e_vec, natural, e_mag, r0, v0, gm, sign, logdet,
        )

    def decode(self, raw_coordinates, context: Mapping[str, Any], *, safe=False):
        if not isinstance(context, Mapping):
            raise TypeError("orbit adapter context must be a mapping")
        theta = self._theta(context)
        state = self.decode_raw(
            raw_coordinates, theta,
            context[self.config.theta_star_name],
            context[self.config.pi_en_name],
            context[self.config.pi_ee_name],
            safe=safe,
        )
        return {
            "g1": state.gamma[..., 0], "g2": state.gamma[..., 1],
            "g3": state.gamma[..., 2], "lom_szs": state.lom_szs, "lom_ar": state.lom_ar,
        }, state.log_abs_det_orbit_wrt_raw

    def decode_values(self, values: Mapping[str, Any], *, safe=False):
        raw = jnp.stack([jnp.asarray(values[name]) for name in self.sampler_coordinate_names], axis=-1)
        return self.decode(raw, values, safe=safe)

    def encode(self, values: Mapping[str, Any]):
        missing = [name for name in self.sampler_coordinate_names if name not in values]
        if missing:
            raise ValueError("Kepler adapter encode requires raw coordinates: " + ", ".join(missing))
        return np.asarray([float(values[name]) for name in self.sampler_coordinate_names])

    def compose_target(self, physical_target: Callable[[KeplerOrbitState], Any]):
        if not callable(physical_target):
            raise TypeError("physical_target must be callable")

        def target(raw, theta, theta_star, pi_en, pi_ee):
            state = self.decode_raw(raw, theta, theta_star, pi_en, pi_ee)
            return jnp.asarray(physical_target(state)) + state.log_abs_det_orbit_wrt_raw

        target.__name__ = "kepler_orbit_physical_target"
        return target

    def metadata(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "sampler_coordinate_names": list(self.sampler_coordinate_names),
            "coordinate_names": list(self.coordinate_names),
            "physical_output_names": list(self.physical_output_names),
            "context_requirements": list(self.context_requirements),
            "configuration": self.config.metadata(),
            "jacobian_convention": "log|det d(g1,g2,g3,lom_szs,lom_ar)/d(raw orbit)|",
            "orbit_jacobian_owner": "kepler_orbit_physical_adapter",
            "raw_coordinate_prior_owner": "model",
            "gapmoe_interface": {
                "coordinate_order": list(self.config.gapmoe_coordinate_order),
                "physical_mapper_owner": "gapmoe",
                "physical_jacobian_included": False,
            },
            "theta_star": {
                "input": "realized_theta_star_mas",
                "scatter_owner": "caller/model",
                "deterministic_flux_relation": False,
            },
            "provenance": dict(self._provenance),
        }


_NATURAL_KEPLER_SAMPLER_NAMES = ("lom_g1", "lom_g2", "lom_g3", "lom_zs", "lom_log_ar")


def kepler_natural_mirror(values: Mapping[str, Any]):
    """Return ``(sign, mirrored)`` for the line-of-sight mirror of a Kepler state.

    The light curve and an isotropic Galactic orbit prior are invariant under
    ``(lom_szs, g3) -> (-lom_szs, -g3)``.  The raw MB21333 chart covers one
    half of each mirror pair: with ``gamma3_branch=b`` its states satisfy
    ``b * (g3 - g1 * lom_szs) > 0`` (the z-component of the velocity normal to
    the binary axis carries the branch sign).  ``sign`` is that indicator
    without the branch factor; ``mirrored`` holds the folded copy.
    """

    g1 = jnp.asarray(values["g1"])
    g3 = jnp.asarray(values["g3"])
    szs = jnp.asarray(values["lom_szs"])
    sign = jnp.sign(g3 - g1 * szs)
    mirrored = dict(values)
    mirrored["g3"] = -g3
    mirrored["lom_szs"] = -szs
    return sign, mirrored


class KeplerNaturalOrbitAdapter:
    """Sample the light-curve Kepler invariants directly.

    The sampler block is ``(lom_g1, lom_g2, lom_g3, lom_zs, lom_log_ar)``
    and decodes to ``g_i = lom_g_i``, ``lom_szs = lom_zs`` and
    ``lom_ar = 1/2 + exp(lom_log_ar)``.  These are the quantities the
    photometry constrains, so unlike the raw chart nothing here is routed
    through ``omega0 ∝ rho/theta_star``: changing the colour/``theta_star`` no
    longer rotates the orbit rates the KMT light curve pins.

    Bound orbits are exactly ``lom_ar > 1/2``, so the log chart is
    unconstrained; the only hard support is the configured ``DS`` interval of
    the raw chart (kept so both charts target the same posterior) and the
    Galactic adapter's own checks.  With a Galactic prior the decoded density
    is ``p(g1,g2,g3,lom_szs,lom_ar)`` itself, so the adapter Jacobian is only
    ``log|d lom_ar/d lom_log_ar| = lom_log_ar``.

    The chart covers both line-of-sight mirror branches (see
    :func:`kepler_natural_mirror`); the raw chart's ``gamma3_branch`` half is
    recovered by folding draws with that function.
    """

    name = "kepler_natural_orbit_adapter"
    kind = "kepler"
    physical_output_names = ("g1", "g2", "g3", "lom_szs", "lom_ar")

    def __init__(
        self,
        *,
        config: KeplerOrbitAdapterConfig | None = None,
        sampler_names: tuple[str, ...] = _NATURAL_KEPLER_SAMPLER_NAMES,
        enforce_ds_bounds: bool = True,
        ds_soft_ceiling: tuple[float, float] | None = None,
        **overrides,
    ):
        if config is not None and overrides:
            raise TypeError("config cannot be combined with adapter configuration overrides")
        config = config or KeplerOrbitAdapterConfig(**overrides)
        if not isinstance(config, KeplerOrbitAdapterConfig):
            raise TypeError("config must be a KeplerOrbitAdapterConfig")
        if ds_soft_ceiling is not None:
            ceiling, width = (float(v) for v in ds_soft_ceiling)
            if not math.isfinite(ceiling) or not (width > 0.0):
                raise ValueError("ds_soft_ceiling needs a finite ceiling and width > 0")
            ds_soft_ceiling = (ceiling, width)
        # The hard DS interval leaves the posterior with a cliff where it still has
        # mass (KB230598: every NUTS divergence was a trajectory crossing DS=15.9).
        # ``ds_soft_ceiling=(c, w)`` multiplies the density by sigmoid((c - DS)/w)
        # so trajectories are turned back before the hard edge.
        self.ds_soft_ceiling = ds_soft_ceiling
        sampler_names = tuple(sampler_names)
        if len(sampler_names) != 5 or len(set(sampler_names)) != 5:
            raise ValueError("sampler_names must be five distinct names")
        if set(sampler_names) & set(self.physical_output_names):
            raise ValueError("sampler_names cannot reuse the decoded output names")
        self.config = config
        self._sampler_names = sampler_names
        self.enforce_ds_bounds = bool(enforce_ds_bounds)
        ds = config.ds_config
        self._ds_bounds = (
            (float(ds.lower), float(ds.upper))
            if getattr(ds, "lower", None) is not None and getattr(ds, "upper", None) is not None
            else (0.0, float("inf"))
        )
        self._provenance = _runtime_provenance()

    @property
    def sampler_coordinate_names(self):
        return self._sampler_names

    @property
    def coordinate_names(self):
        return tuple(f"z_{name}" for name in self._sampler_names)

    @property
    def context_requirements(self):
        return tuple(
            _PHYSICAL_THETA_ORDER
            + (self.config.theta_star_name, self.config.pi_en_name, self.config.pi_ee_name)
        )

    @property
    def lom_reference_epoch(self):
        return self.config.lom_reference_epoch

    def natural_from_sampler(self, raw):
        raw = _as_float_array(raw)
        half = jnp.asarray(0.5, dtype=raw.dtype)
        return jnp.concatenate((raw[..., :4], half + jnp.exp(raw[..., 4:5])), axis=-1)

    def distance_source(self, natural, theta, theta_star, pi_en, pi_ee, *, safe=False):
        """``DS`` implied by the natural state (the Galactic map's formula)."""

        natural = _as_float_array(natural)
        dtype = natural.dtype
        tiny = jnp.finfo(dtype).tiny
        theta = theta[..., jnp.asarray(
            _permutation(self.config.theta_coordinate_order, _THETA_ORDER, "theta_coordinate_order"),
            dtype=jnp.int32,
        )]
        g1, g2, g3, szs, ar = (natural[..., i] for i in range(5))
        rho = jnp.asarray(self.config.rho_max, dtype=dtype) * jax.nn.sigmoid(theta[..., 5])
        s = jnp.exp(theta[..., 4])
        pi_e = jnp.hypot(pi_en, pi_ee)
        if safe:
            rho, pi_e = jnp.maximum(rho, tiny), jnp.maximum(pi_e, tiny)
        theta_e = theta_star / rho
        ml = theta_e / jnp.asarray(self.config.kappa, dtype=dtype) / pi_e
        scale = jnp.cbrt(
            s**3 * ar * jnp.sqrt(1.0 + szs**2) * (g1 * g1 + g2 * g2 + g3 * g3)
            / (ml * jnp.asarray(self.config.gravitational_constant, dtype=dtype))
            / (2.0 * ar - 1.0)
        )
        den = scale - pi_e
        if safe:
            den = _signed_safe(den, tiny)
        return 1.0 / (den * theta_e)

    def decode(self, raw_coordinates, context: Mapping[str, Any], *, safe=False):
        if not isinstance(context, Mapping):
            raise TypeError("orbit adapter context must be a mapping")
        raw = _as_float_array(raw_coordinates)
        if raw.shape[-1:] != (5,):
            raise ValueError("natural Kepler coordinates must have a final dimension of length five")
        natural = self.natural_from_sampler(raw)
        logdet = raw[..., 4]
        valid = jnp.all(jnp.isfinite(natural), axis=-1) & jnp.isfinite(logdet)
        if self.enforce_ds_bounds or self.ds_soft_ceiling is not None:
            theta = _theta_from_named_values(context, self.config)
            ds = self.distance_source(
                natural, theta,
                jnp.asarray(context[self.config.theta_star_name]),
                jnp.asarray(context[self.config.pi_en_name]),
                jnp.asarray(context[self.config.pi_ee_name]),
                safe=True,
            )
            valid = valid & jnp.isfinite(ds)
            if self.enforce_ds_bounds:
                lower, upper = self._ds_bounds
                valid = valid & (ds > lower) & (ds < upper)
            if self.ds_soft_ceiling is not None:
                ceiling, width = self.ds_soft_ceiling
                safe_ds = jnp.where(jnp.isfinite(ds), ds, ceiling)
                logdet = logdet + jax.nn.log_sigmoid((ceiling - safe_ds) / width)
        logdet = jnp.where(valid, logdet, -jnp.inf)
        return {
            name: natural[..., index]
            for index, name in enumerate(self.physical_output_names)
        }, logdet

    def decode_values(self, values: Mapping[str, Any], *, safe=False):
        raw = jnp.stack([jnp.asarray(values[name]) for name in self._sampler_names], axis=-1)
        return self.decode(raw, values, safe=safe)

    def encode(self, values: Mapping[str, Any]):
        """Sampler coordinates from sampler names or decoded ``g``/``lom`` values."""

        if all(name in values for name in self._sampler_names):
            return np.asarray([float(values[name]) for name in self._sampler_names])
        missing = [name for name in self.physical_output_names if name not in values]
        if missing:
            raise ValueError(
                "natural Kepler encode requires either "
                + ", ".join(self._sampler_names) + " or " + ", ".join(self.physical_output_names)
            )
        ar = float(values["lom_ar"])
        if not ar > 0.5:
            raise ValueError("lom_ar must exceed 1/2 for a bound orbit")
        return np.asarray([
            float(values["g1"]), float(values["g2"]), float(values["g3"]),
            float(values["lom_szs"]), math.log(ar - 0.5),
        ])

    def metadata(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "sampler_coordinate_names": list(self.sampler_coordinate_names),
            "coordinate_names": list(self.coordinate_names),
            "physical_output_names": list(self.physical_output_names),
            "context_requirements": list(self.context_requirements),
            "configuration": self.config.metadata(),
            "map": "g_i=lom_g_i, lom_szs=lom_zs, lom_ar=1/2+exp(lom_log_ar)",
            "jacobian_convention": "log|det d(g1,g2,g3,lom_szs,lom_ar)/d(sampler)| = lom_log_ar",
            "ds_bounds": list(self._ds_bounds) if self.enforce_ds_bounds else None,
            "mirror_branches": "both; fold with kepler_natural_mirror",
            "raw_coordinate_prior_owner": "model",
            "provenance": dict(self._provenance),
        }


_GALACTIC_PHYSICAL_NAMES = ("ML", "DL", "DS", "mu_N", "mu_E")
# The HMC Jacobian must not contain the classical (e, omega, nu) elements.
# Normalizing the Laplace--Runge--Lenz vector introduces a 1/e derivative at
# the circular orbit.  Use Cartesian in-plane LRL components and the current
# in-plane phase for the HMC map; classical elements remain reporting-only.
_GALACTIC_ORBIT_NAMES = (
    "orbital_radi", "e_p", "e_q", "cos_i", "Om_NE", "lam"
)
_GALACTIC_CLASSICAL_ORBIT_NAMES = (
    "orbital_radi", "e", "cos_i", "Om_NE", "om", "nu"
)


def _signed_safe(value, tiny):
    """Keep a denominator finite without changing its sign away from zero."""

    return jnp.where(
        jnp.abs(value) > tiny,
        value,
        jnp.where(value < 0.0, -tiny, tiny),
    )


def _kepler_galactic_map_classical(theta, theta_star, v_earth, *, config, safe=False):
    """MOASARC-owned LC-to-Galactic Kepler map.

    The expression intentionally mirrors gapmoe's historical
    ``BinaryKeplerParamType`` algebra, but the ownership is different: this
    function is part of the MOASARC parameterization contract and gapmoe only
    evaluates ``log_density((ML, DL, DS, mu_N, mu_E), ...)`` afterwards.

    ``theta`` is ordered as ``(t0,tE,u0,rho,q,s,alpha,piEN,piEE,g1,g2,g3,
    lom_szs,lom_ar)``.  The returned 14-vector is the full physical geometry
    used for the square Jacobian; the public adapter exposes the five Galactic
    coordinates plus the six Kepler geometry diagnostics.
    """

    theta = jnp.asarray(theta)
    theta_star = jnp.asarray(theta_star, dtype=theta.dtype)
    v_earth = jnp.asarray(v_earth, dtype=theta.dtype)
    dtype = theta.dtype
    tiny = jnp.finfo(dtype).tiny
    t0, t_e, u0, rho, q, s, alpha, pi_en, pi_ee, g1, g2, g3, lom_szs, lom_ar = [
        theta[..., index] for index in range(14)
    ]
    rho_den = jnp.maximum(rho, tiny) if safe else rho
    pi_e = jnp.hypot(pi_en, pi_ee)
    pi_e_den = jnp.maximum(pi_e, tiny) if safe else pi_e
    th_e = theta_star / rho_den
    ml = th_e / jnp.asarray(MB21333_KAPPA, dtype=dtype) / pi_e_den
    t_e_den = jnp.maximum(t_e, tiny) if safe else t_e
    murel_geo = th_e / t_e_den * jnp.asarray(MB21333_DAYS_PER_YEAR, dtype=dtype)
    murel_n_geo = murel_geo * pi_en / pi_e_den
    murel_e_geo = murel_geo * pi_ee / pi_e_den

    gamma_sq = g1 * g1 + g2 * g2 + g3 * g3
    lom_den = _signed_safe(2.0 * lom_ar - 1.0, tiny) if safe else (2.0 * lom_ar - 1.0)
    ds_scale = jnp.cbrt(
        s**3 * lom_ar * jnp.sqrt(1.0 + lom_szs**2) * gamma_sq
        / (ml * jnp.asarray(MB21333_GRAVITATIONAL_CONSTANT, dtype=dtype))
        / lom_den
    )
    ds_den = _signed_safe(ds_scale - pi_e, tiny) if safe else (ds_scale - pi_e)
    ds = 1.0 / (ds_den * th_e)

    pi_rel = th_e * pi_e
    dl_den = pi_rel + 1.0 / ds
    dl_den = _signed_safe(dl_den, tiny) if safe else dl_den
    dl = 1.0 / dl_den
    mu_n = murel_n_geo + th_e * pi_e * v_earth[0]
    mu_e = murel_e_geo + th_e * pi_e * v_earth[1]

    re = dl * th_e
    a_norm = lom_ar * s * jnp.sqrt(1.0 + lom_szs**2)
    orbital_radi = re * a_norm
    r = re[..., None] * s[..., None] * jnp.stack(
        (jnp.ones_like(lom_szs), jnp.zeros_like(lom_szs), lom_szs), axis=-1
    )
    v = re[..., None] * s[..., None] * jnp.stack((g1, g2, g3), axis=-1)
    h = jnp.cross(r, v)
    h_norm = jnp.sqrt(jnp.sum(h * h, axis=-1))
    h_den = jnp.maximum(h_norm, tiny) if safe else h_norm
    a_vec = jnp.cross(v, h) / (jnp.asarray(MB21333_GRAVITATIONAL_CONSTANT, dtype=dtype) * ml)[..., None]
    r_norm = jnp.sqrt(jnp.sum(r * r, axis=-1))
    r_den = jnp.maximum(r_norm, tiny) if safe else r_norm
    a_vec = a_vec - r / r_den[..., None]
    e = jnp.sqrt(jnp.sum(a_vec * a_vec, axis=-1))
    e_den = jnp.maximum(e, tiny) if safe else e
    z = h / h_den[..., None]
    x = a_vec / e_den[..., None]
    y = jnp.cross(z, x)
    cos_i = z[..., 2]
    sin_i_sq = jnp.maximum(1.0 - cos_i * cos_i, tiny) if safe else (1.0 - cos_i * cos_i)
    sin_i = jnp.sqrt(sin_i_sq)
    sin_om0 = z[..., 0] / sin_i
    cos_om0 = -z[..., 1] / sin_i
    om0 = jnp.arctan2(sin_om0, cos_om0)
    om_ne = om0 + jnp.arctan2(pi_ee, pi_en) - alpha
    om_ne = jnp.arctan2(jnp.sin(om_ne), jnp.cos(om_ne))
    sin_om = x[..., 2] / sin_i
    cos_om = y[..., 2] / sin_i
    om = jnp.arctan2(sin_om, cos_om)
    cos_nu = jnp.sum(r * x, axis=-1) / r_den
    sin_nu = jnp.sum(r * y, axis=-1) / r_den
    nu = jnp.arctan2(sin_nu, cos_nu)
    return jnp.stack(
        (t0, u0, q, ml, dl, ds, mu_n, mu_e, orbital_radi, e,
         cos_i, om_ne, om, nu), axis=-1
    )


def _kepler_galactic_map(theta, theta_star, v_earth, *, config, safe=False):
    """Smooth LC-to-Galactic Kepler map used by the HMC target.

    The physical Galactic block is unchanged, but the orbital diagnostics in
    the square change-of-variables map are ``(orbital_radi, e_p, e_q,
    cos_i, Om_NE, lam)``.  ``(e_p, e_q)`` are the Laplace--Runge--Lenz vector
    components in the ascending-node basis and ``lam`` is the instantaneous
    argument of latitude in that basis.

    No quantity is divided by ``|e|``.  Thus the map and its autodiff
    Jacobian have a finite circular limit.  The classical helper above is
    retained only for reporting and compatibility diagnostics; it is not part
    of the HMC target.
    """

    theta = jnp.asarray(theta)
    theta_star = jnp.asarray(theta_star, dtype=theta.dtype)
    v_earth = jnp.asarray(v_earth, dtype=theta.dtype)
    dtype = theta.dtype
    tiny = jnp.finfo(dtype).tiny
    t0, t_e, u0, rho, q, s, alpha, pi_en, pi_ee, g1, g2, g3, lom_szs, lom_ar = [
        theta[..., index] for index in range(14)
    ]

    rho_den = jnp.maximum(rho, tiny) if safe else rho
    pi_e = jnp.hypot(pi_en, pi_ee)
    pi_e_den = jnp.maximum(pi_e, tiny) if safe else pi_e
    th_e = theta_star / rho_den
    ml = th_e / jnp.asarray(MB21333_KAPPA, dtype=dtype) / pi_e_den
    t_e_den = jnp.maximum(t_e, tiny) if safe else t_e
    murel_geo = th_e / t_e_den * jnp.asarray(MB21333_DAYS_PER_YEAR, dtype=dtype)
    murel_n_geo = murel_geo * pi_en / pi_e_den
    murel_e_geo = murel_geo * pi_ee / pi_e_den

    gamma_sq = g1 * g1 + g2 * g2 + g3 * g3
    lom_den = _signed_safe(2.0 * lom_ar - 1.0, tiny) if safe else (2.0 * lom_ar - 1.0)
    ds_scale = jnp.cbrt(
        s**3 * lom_ar * jnp.sqrt(1.0 + lom_szs**2) * gamma_sq
        / (ml * jnp.asarray(MB21333_GRAVITATIONAL_CONSTANT, dtype=dtype))
        / lom_den
    )
    ds_den = _signed_safe(ds_scale - pi_e, tiny) if safe else (ds_scale - pi_e)
    ds = 1.0 / (ds_den * th_e)

    pi_rel = th_e * pi_e
    dl_den = _signed_safe(pi_rel + 1.0 / ds, tiny) if safe else (pi_rel + 1.0 / ds)
    dl = 1.0 / dl_den
    mu_n = murel_n_geo + th_e * pi_e * v_earth[0]
    mu_e = murel_e_geo + th_e * pi_e * v_earth[1]

    re = dl * th_e
    a_norm = lom_ar * s * jnp.sqrt(1.0 + lom_szs**2)
    orbital_radi = re * a_norm

    # The reference state is expressed in the instantaneous binary-axis
    # frame. Its angular-momentum frame is independent of the eccentricity
    # vector, which gives a finite e=0 limit.
    r = re[..., None] * s[..., None] * jnp.stack(
        (jnp.ones_like(lom_szs), jnp.zeros_like(lom_szs), lom_szs), axis=-1
    )
    v = re[..., None] * s[..., None] * jnp.stack((g1, g2, g3), axis=-1)
    h = jnp.cross(r, v)
    h_norm = jnp.sqrt(jnp.sum(h * h, axis=-1))
    h_den = jnp.maximum(h_norm, tiny) if safe else h_norm
    z = h / h_den[..., None]
    cos_i = z[..., 2]
    sin_i_sq = jnp.maximum(1.0 - cos_i * cos_i, tiny) if safe else (1.0 - cos_i * cos_i)
    sin_i = jnp.sqrt(sin_i_sq)

    # Ascending-node basis depends on angular momentum, not A/|A|.
    p_hat = jnp.stack(
        (-z[..., 1] / sin_i, z[..., 0] / sin_i, jnp.zeros_like(sin_i)), axis=-1
    )
    q_hat = jnp.cross(z, p_hat)
    r_norm = jnp.sqrt(jnp.sum(r * r, axis=-1))
    r_den = jnp.maximum(r_norm, tiny) if safe else r_norm
    a_vec = jnp.cross(v, h) / (
        jnp.asarray(MB21333_GRAVITATIONAL_CONSTANT, dtype=dtype) * ml
    )[..., None]
    a_vec = a_vec - r / r_den[..., None]
    e_p = jnp.sum(a_vec * p_hat, axis=-1)
    e_q = jnp.sum(a_vec * q_hat, axis=-1)

    om0 = jnp.arctan2(z[..., 0] / sin_i, -z[..., 1] / sin_i)
    om_ne = om0 + jnp.arctan2(pi_ee, pi_en) - alpha
    om_ne = jnp.arctan2(jnp.sin(om_ne), jnp.cos(om_ne))
    r_hat = r / r_den[..., None]
    lam = jnp.arctan2(
        jnp.sum(r_hat * q_hat, axis=-1),
        jnp.sum(r_hat * p_hat, axis=-1),
    )

    return jnp.stack(
        (t0, u0, q, ml, dl, ds, mu_n, mu_e, orbital_radi,
         e_p, e_q, cos_i, om_ne, lam), axis=-1
    )


_KEPLER_ORBIT_PRIOR_MODES = ("true-anomaly", "time-thermal", "time-uniform")


@dataclass(frozen=True)
class KeplerOrbitPrior:
    """Orbit-phase and eccentricity factor on top of the Galactic Kepler term.

    The Galactic Kepler term (gapmoe density times the Jacobian of
    :func:`_kepler_galactic_map`) is flat in ``(e_p, e_q, cos_i, Om_NE, lam)``.
    That is a thermal eccentricity, ``p(e) = 2e``, and a phase that is uniform
    in the true anomaly.  This factor reweights it to

    * ``"true-anomaly"``: no change (the historical prior);
    * ``"time-thermal"``: uniform in time (mean anomaly), thermal ``e``;
    * ``"time-uniform"``: uniform in time and ``p(e) ~ e / sqrt(e^2+core^2)``,
      i.e. uniform ``e`` with a soft core so the density in ``(e_p, e_q)`` is
      ``1/sqrt(e^2+core^2)`` -- smooth at the circular orbit, gradient bounded
      by ``1/(2 core)``.

    Everything is written in the light-curve invariants ``(g1, g2, g3,
    lom_szs, lom_ar)``, without trigonometric functions or square roots.
    With ``r ~ (1, 0, z)`` and ``v ~ g`` (common scale cancels),
    vis-viva and ``h^2 = GM a (1-e^2)`` give

        1 - e^2 = Y / X,   X = |g|^2 (1+z^2) ar^2,
                           Y = |(1,0,z) x g|^2 (2 ar - 1),

    and ``1 + e cos(nu) = ar (1 - e^2)``.  The time weight
    ``dM/dnu = (1-e^2)^{3/2} / (1 + e cos nu)^2`` is therefore
    ``sqrt(X/Y) / ar^2``.  The ``nu``-marginal of the weight is 2 pi for every
    ``e``, so the time weight leaves the eccentricity marginal unchanged.
    """

    mode: str = "time-uniform"
    core: float = 0.05

    names = ("g1", "g2", "g3", "lom_szs", "lom_ar")

    def __post_init__(self):
        if self.mode not in _KEPLER_ORBIT_PRIOR_MODES:
            raise ValueError(
                "KeplerOrbitPrior mode must be one of "
                + ", ".join(_KEPLER_ORBIT_PRIOR_MODES)
            )
        if not (math.isfinite(self.core) and self.core > 0.0):
            raise ValueError("KeplerOrbitPrior core must be finite and positive")

    def log_density(self, values):
        if self.mode == "true-anomaly":
            return jnp.zeros_like(jnp.asarray(values["lom_ar"]))
        g1 = jnp.asarray(values["g1"])
        g2 = jnp.asarray(values["g2"])
        g3 = jnp.asarray(values["g3"])
        zs = jnp.asarray(values["lom_szs"])
        ar = jnp.asarray(values["lom_ar"])
        tiny = jnp.finfo(jnp.result_type(g1, ar)).tiny
        rho2 = 1.0 + zs * zs
        cz = zs * g1 - g3
        gam2 = g1 * g1 + g2 * g2 + g3 * g3
        hc2 = g2 * g2 * rho2 + cz * cz
        x = gam2 * rho2 * ar * ar
        # Unbound states are rejected by the adapter support; the clamp only
        # keeps this factor finite on the discarded branch.
        y = jnp.maximum(hc2 * (2.0 * ar - 1.0), tiny)
        log_x = jnp.log(jnp.maximum(x, tiny))
        log_y = jnp.log(y)
        two_log_ar = 2.0 * jnp.log(ar)
        if self.mode == "time-thermal":
            return 0.5 * (log_x - log_y) - two_log_ar
        # e^2 + core^2 = ((1+core^2) X - Y) / X
        core_term = jnp.log(jnp.maximum((1.0 + self.core * self.core) * x - y, tiny))
        return log_x - 0.5 * (log_y + core_term) - two_log_ar

    def jax_log_density(self, values):
        return self.log_density(values)

    def metadata(self):
        return {"kind": "KeplerOrbitPrior", "mode": self.mode, "core": float(self.core)}


class KeplerGalacticPhysicalAdapter:
    """Map decoded Kepler light-curve values to Galactic physical values.

    This is deliberately separate from :class:`KeplerOrbitPhysicalAdapter`.
    The latter owns only the raw five-dimensional orbit chart.  This adapter
    owns the event-dependent transformation to ``(ML, DL, DS, mu_N, mu_E)``
    and its full 14-dimensional Jacobian.  A provider passed to
    ``BayesModel.galactic_prior`` therefore sees final physical values and
    does not perform a second light-curve transformation.
    """

    name = "kepler_galactic_physical_adapter"
    kind = "galactic_physical"
    input_names = _GAPMOE_KEPLER_ORDER
    physical_output_names = _GALACTIC_PHYSICAL_NAMES + _GALACTIC_ORBIT_NAMES

    def __init__(
        self,
        *,
        v_earth,
        theta_star_name="theta_star",
        config=None,
        orbit_adapter=None,
    ):
        if orbit_adapter is not None:
            # Share the orbit adapter's configuration so the two maps cannot
            # disagree (eccentricity chart, DS chart, reference epoch, branch).
            if config is not None:
                raise ValueError("pass either orbit_adapter or config, not both")
            config = getattr(orbit_adapter, "config", None)
        v_earth = np.asarray(v_earth, dtype=float)
        if v_earth.shape != (2,) or not np.all(np.isfinite(v_earth)):
            raise ValueError("v_earth must be a finite (v_N, v_E) pair")
        if not isinstance(theta_star_name, str) or not theta_star_name:
            raise ValueError("theta_star_name must be a non-empty string")
        if config is None:
            config = KeplerOrbitAdapterConfig()
        if not isinstance(config, KeplerOrbitAdapterConfig):
            raise TypeError("config must be a KeplerOrbitAdapterConfig")
        self.v_earth = tuple(float(value) for value in v_earth)
        self.theta_star_name = theta_star_name
        self.config = config
        self.required_model_names = tuple(self.input_names) + (theta_star_name,)
        self._jacobian_fn = jax.jit(jax.jacfwd(self._map_exact, argnums=0))
        self._safe_jacobian_fn = jax.jit(jax.jacfwd(self._map_safe, argnums=0))
        self._provenance = _runtime_provenance()

    def _map_exact(self, theta, theta_star):
        return _kepler_galactic_map(
            theta, theta_star, self.v_earth, config=self.config, safe=False
        )

    def _map_safe(self, theta, theta_star):
        return _kepler_galactic_map(
            theta, theta_star, self.v_earth, config=self.config, safe=True
        )

    def _theta(self, values):
        return jnp.stack([jnp.asarray(values[name]) for name in self.input_names], axis=-1)

    def support_values(self, values: Mapping[str, Any]):
        """Check physical support without constructing the 14x14 Jacobian.

        This predicate is intentionally a cheap necessary-support check.  The
        full ``decode_values`` call still owns the exact Jacobian/sign test and
        returns ``-inf`` for any state that fails that stricter contract.
        """

        missing = [name for name in self.required_model_names if name not in values]
        if missing:
            raise ValueError(
                "Kepler Galactic adapter requires model values: " + ", ".join(missing)
            )
        theta = self._theta(values)
        theta_star = jnp.asarray(values[self.theta_star_name])
        out = self._map_safe(theta, theta_star)
        pi_e = jnp.hypot(theta[..., 7], theta[..., 8])
        return (
            jnp.all(jnp.isfinite(out))
            & jnp.isfinite(theta_star)
            & (theta_star > 0.0)
            & (pi_e > jnp.finfo(theta.dtype).tiny)
            & (out[..., 3] > 0.0)
            & (out[..., 4] > 0.0)
            & (out[..., 5] > out[..., 4])
            & (out[..., 8] > 0.0)
            & (jnp.sum(out[..., 9:11] ** 2, axis=-1) < 1.0)
            & (jnp.abs(out[..., 11]) <= 1.0)
        )

    def decode_values(self, values: Mapping[str, Any], *, safe=False):
        missing = [name for name in self.required_model_names if name not in values]
        if missing:
            raise ValueError(
                "Kepler Galactic adapter requires model values: " + ", ".join(missing)
            )
        theta = self._theta(values)
        theta_star = jnp.asarray(values[self.theta_star_name])
        map_fn = self._map_safe if safe else self._map_exact
        jac_fn = self._safe_jacobian_fn if safe else self._jacobian_fn
        out = map_fn(theta, theta_star)
        jacobian = jac_fn(theta, theta_star)
        sign, logdet = jnp.linalg.slogdet(jacobian)
        pi_e = jnp.hypot(theta[..., 7], theta[..., 8])
        valid = (
            jnp.all(jnp.isfinite(out))
            & jnp.isfinite(logdet)
            & (sign != 0.0)
            & (pi_e > jnp.finfo(theta.dtype).tiny)
            & jnp.isfinite(theta_star)
            & (theta_star > 0.0)
            & (out[..., 3] > 0.0)
            & (out[..., 4] > 0.0)
            & (out[..., 5] > out[..., 4])
            & (out[..., 8] > 0.0)
            & (jnp.sum(out[..., 9:11] ** 2, axis=-1) < 1.0)
            & (jnp.abs(out[..., 11]) <= 1.0)
        )
        logdet = jnp.where(valid, logdet, -jnp.inf)
        names = self.physical_output_names
        indices = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
        derived = {name: out[..., index] for name, index in zip(names, indices)}
        return derived, logdet

    def classical_diagnostics(self, values: Mapping[str, Any], *, safe=True):
        """Return classical Kepler elements for reporting only.

        These angles are not evaluated in the HMC map or its Jacobian. At
        e=0 they are finite representatives because the physical angles are
        undefined there.
        """

        missing = [name for name in self.required_model_names if name not in values]
        if missing:
            raise ValueError(
                "Kepler Galactic adapter requires model values: " + ", ".join(missing)
            )
        theta = self._theta(values)
        theta_star = jnp.asarray(values[self.theta_star_name])
        out = _kepler_galactic_map_classical(
            theta, theta_star, self.v_earth, config=self.config, safe=safe
        )
        return {
            name: out[..., index]
            for name, index in zip(_GALACTIC_CLASSICAL_ORBIT_NAMES, range(8, 14))
        }

    def metadata(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "input_names": list(self.input_names),
            "required_model_names": list(self.required_model_names),
            "physical_output_names": list(self.physical_output_names),
            "v_earth": list(self.v_earth),
            "jacobian_convention": (
                "log|det d(t0,u0,q,ML,DL,DS,mu_N,mu_E,orbital_radi,e_p,e_q,"
                "cos_i,Om_NE,lam)/d(t0,tE,u0,rho,q,s,alpha,piEN,piEE,"
                "g1,g2,g3,lom_szs,lom_ar)|"
            ),
            "orbit_coordinate_convention": {
                "hmc": ["orbital_radi", "e_p", "e_q", "cos_i", "Om_NE", "lam"],
                "e_p_e_q": "Laplace-Runge-Lenz components in the ascending-node basis",
                "lam": "instantaneous argument of latitude in the same basis",
                "classical_elements": "reporting-only; not part of the HMC Jacobian",
                "classical_names": list(_GALACTIC_CLASSICAL_ORBIT_NAMES),
                "reporting_api": "classical_diagnostics(values)",
            },
            "physical_mapper_owner": "moasarc",
            "provider_output_names": list(_GALACTIC_PHYSICAL_NAMES),
            "galactic_provider_role": "density_only",
            "configuration": self.config.metadata(),
            "provenance": dict(self._provenance),
        }


# ---------------------------------------------------------------------------
# Circular LOM in the MB21333 ``q`` chart.  The raw block is (DS_raw, q1, q2):
# DS and the two instantaneous circular-rate coordinates.  It is the e=0 limit
# of the Kepler chart above and reuses its exact q -> gamma map.
# ---------------------------------------------------------------------------
_Q_RAW_ORDER = ("DS_raw", "q1", "q2")


@dataclass(frozen=True)
class CircularQOrbitAdapterConfig:
    """Configuration of the circular-LOM ``q`` orbit chart ``(DS_raw, q1, q2)``."""

    ds_config: DSRawConfig = field(
        default_factory=lambda: DSRawConfig("logit", 0.1, 15.9)
    )
    rho_max: float = MB21333_RHO_MAX
    kappa: float = MB21333_KAPPA
    gravitational_constant: float = MB21333_GRAVITATIONAL_CONSTANT
    days_per_year: float = MB21333_DAYS_PER_YEAR
    gamma3_branch: int | str = 1
    theta_coordinate_order: tuple[str, ...] = _THETA_ORDER
    coordinate_order: tuple[str, ...] = _Q_RAW_ORDER
    gapmoe_coordinate_order: tuple[str, ...] = _GAPMOE_CIRCULAR_ORDER
    theta_star_name: str = "theta_star"
    pi_en_name: str = "piEN"
    pi_ee_name: str = "piEE"
    lom_reference_epoch: float | None = None

    def __post_init__(self):
        # Validation, coercion and metadata are shared with the Kepler config.
        kepler = self.to_kepler()
        for name in (
            "ds_config", "rho_max", "kappa", "gravitational_constant",
            "days_per_year", "gamma3_branch", "theta_coordinate_order",
            "theta_star_name", "pi_en_name", "pi_ee_name", "lom_reference_epoch",
        ):
            object.__setattr__(self, name, getattr(kepler, name))
        _permutation(self.coordinate_order, _Q_RAW_ORDER, "coordinate_order")
        _permutation(self.gapmoe_coordinate_order, _GAPMOE_CIRCULAR_ORDER, "gapmoe_coordinate_order")
        object.__setattr__(self, "coordinate_order", tuple(self.coordinate_order))
        object.__setattr__(self, "gapmoe_coordinate_order", tuple(self.gapmoe_coordinate_order))

    def to_kepler(self) -> KeplerOrbitAdapterConfig:
        return KeplerOrbitAdapterConfig(
            ds_config=self.ds_config,
            rho_max=self.rho_max,
            kappa=self.kappa,
            gravitational_constant=self.gravitational_constant,
            days_per_year=self.days_per_year,
            gamma3_branch=self.gamma3_branch,
            theta_coordinate_order=self.theta_coordinate_order,
            theta_star_name=self.theta_star_name,
            pi_en_name=self.pi_en_name,
            pi_ee_name=self.pi_ee_name,
            lom_reference_epoch=self.lom_reference_epoch,
        )

    def metadata(self):
        result = self.to_kepler().metadata()
        for key in ("eccentricity_mode", "eccentricity_scale", "coordinate_order",
                    "gapmoe_coordinate_order"):
            result.pop(key, None)
        result["coordinate_order"] = list(self.coordinate_order)
        result["gapmoe_coordinate_order"] = list(self.gapmoe_coordinate_order)
        return result


class CircularQOrbitState(NamedTuple):
    """Differentiable output of :class:`CircularQOrbitPhysicalAdapter`."""

    orbit_raw: Any
    ds: Any
    rate_squared: Any
    gamma: Any
    gamma_jacobian_sign: Any
    log_abs_det_orbit_wrt_raw: Any


class CircularQOrbitPhysicalAdapter:
    """Decode the circular-LOM ``q`` chart ``(DS_raw, q1, q2)`` to ``(g1,g2,g3)``.

    This is the ``orbit='q'`` adapter.  It owns only the raw-to-gamma map and
    its exact 3x3 Jacobian; the LC-to-Galactic map is
    :class:`CircularGalacticPhysicalAdapter`.
    """

    name = "circular_q_orbit_physical_adapter"
    kind = "q"
    physical_output_names = ("g1", "g2", "g3")

    def __init__(self, *, config: CircularQOrbitAdapterConfig | None = None, **overrides):
        if config is not None and overrides:
            raise TypeError("config cannot be combined with adapter configuration overrides")
        config = config or CircularQOrbitAdapterConfig(**overrides)
        if not isinstance(config, CircularQOrbitAdapterConfig):
            raise TypeError("config must be a CircularQOrbitAdapterConfig")
        self.config = config
        self._kepler = config.to_kepler()
        self._raw_permutation = _permutation(config.coordinate_order, _Q_RAW_ORDER, "coordinate_order")
        self._theta_permutation = _permutation(
            config.theta_coordinate_order, _THETA_ORDER, "theta_coordinate_order"
        )
        self._jacobian_fn = jax.jit(jax.jacfwd(self._gamma_exact, argnums=0))
        self._safe_jacobian_fn = jax.jit(jax.jacfwd(self._gamma_safe, argnums=0))
        self._provenance = _runtime_provenance()

    @property
    def sampler_coordinate_names(self):
        return tuple(self.config.coordinate_order)

    @property
    def coordinate_names(self):
        return tuple(f"z_{name}" for name in self.config.coordinate_order)

    @property
    def context_requirements(self):
        return tuple(
            _PHYSICAL_THETA_ORDER
            + (self.config.theta_star_name, self.config.pi_en_name, self.config.pi_ee_name)
        )

    @property
    def lom_reference_epoch(self):
        return self.config.lom_reference_epoch

    def _raw_canonical(self, raw):
        return _canonical_named(raw, self.config.coordinate_order, _Q_RAW_ORDER, "coordinate_order")

    def _theta(self, values):
        return _theta_from_named_values(values, self.config)

    def _gamma(self, raw, theta, theta_star, pi_en, pi_ee, safe):
        raw = self._raw_canonical(raw)
        theta = theta[..., jnp.asarray(self._theta_permutation, dtype=jnp.int32)]
        padded = jnp.concatenate((raw, jnp.zeros_like(raw[..., :2])), axis=-1)
        ds, *_rest, rate_squared = _scale_squared_kepler(
            padded, theta, theta_star, pi_en, pi_ee, self._kepler, safe=safe
        )
        gamma = _gamma_from_q_with_config(
            padded, theta, theta_star, pi_en, pi_ee, self._kepler, safe=safe
        )
        return gamma, ds, rate_squared

    def _gamma_exact(self, raw, theta, theta_star, pi_en, pi_ee):
        return self._gamma(raw, theta, theta_star, pi_en, pi_ee, False)[0]

    def _gamma_safe(self, raw, theta, theta_star, pi_en, pi_ee):
        return self._gamma(raw, theta, theta_star, pi_en, pi_ee, True)[0]

    def log_abs_det_orbit_wrt_raw(self, raw, theta, theta_star, pi_en, pi_ee, *, safe=False):
        fn = self._safe_jacobian_fn if safe else self._jacobian_fn
        sign, logdet = jnp.linalg.slogdet(fn(raw, theta, theta_star, pi_en, pi_ee))
        return jnp.where((sign != 0.0) & jnp.isfinite(logdet), logdet, -jnp.inf)

    def decode_raw(self, raw, theta, theta_star, pi_en, pi_ee, *, safe=False):
        raw = _as_float_array(raw)
        if raw.shape[-1:] != (3,):
            raise ValueError("q-chart orbit raw coordinates must have a final dimension of length three")
        theta = _as_float_array(theta)
        gamma, ds, rate_squared = self._gamma(raw, theta, theta_star, pi_en, pi_ee, safe)
        fn = self._safe_jacobian_fn if safe else self._jacobian_fn
        sign, logdet = jnp.linalg.slogdet(fn(raw, theta, theta_star, pi_en, pi_ee))
        pi_e = jnp.hypot(pi_en, pi_ee)
        valid = (
            (sign != 0.0) & jnp.all(jnp.isfinite(gamma)) & jnp.isfinite(logdet)
            & jnp.isfinite(pi_e) & (pi_e > jnp.finfo(jnp.asarray(pi_e).dtype).tiny)
            & jnp.isfinite(theta_star) & (jnp.asarray(theta_star) > 0.0)
        )
        logdet = jnp.where(valid, logdet, -jnp.inf)
        return CircularQOrbitState(self._raw_canonical(raw), ds, rate_squared, gamma, sign, logdet)

    def decode(self, raw_coordinates, context: Mapping[str, Any], *, safe=False):
        if not isinstance(context, Mapping):
            raise TypeError("orbit adapter context must be a mapping")
        state = self.decode_raw(
            raw_coordinates, self._theta(context),
            context[self.config.theta_star_name],
            context[self.config.pi_en_name],
            context[self.config.pi_ee_name],
            safe=safe,
        )
        return {
            "g1": state.gamma[..., 0], "g2": state.gamma[..., 1], "g3": state.gamma[..., 2],
        }, state.log_abs_det_orbit_wrt_raw

    def decode_values(self, values: Mapping[str, Any], *, safe=False):
        raw = jnp.stack([jnp.asarray(values[name]) for name in self.sampler_coordinate_names], axis=-1)
        return self.decode(raw, values, safe=safe)

    def encode(self, values: Mapping[str, Any]):
        missing = [name for name in self.sampler_coordinate_names if name not in values]
        if missing:
            raise ValueError("q-chart adapter encode requires raw coordinates: " + ", ".join(missing))
        return np.asarray([float(values[name]) for name in self.sampler_coordinate_names])

    def metadata(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "sampler_coordinate_names": list(self.sampler_coordinate_names),
            "coordinate_names": list(self.coordinate_names),
            "physical_output_names": list(self.physical_output_names),
            "context_requirements": list(self.context_requirements),
            "configuration": self.config.metadata(),
            "jacobian_convention": "log|det d(g1,g2,g3)/d(DS_raw,q1,q2)|",
            "orbit_jacobian_owner": "circular_q_orbit_physical_adapter",
            "raw_coordinate_prior_owner": "model",
            "provenance": dict(self._provenance),
        }


_CIRCULAR_ORBIT_NAMES = ("orbital_radi", "cos_i", "Om_NE", "lam")


def _circular_galactic_map(theta12, theta_star, v_earth, *, config, safe=False):
    """Circular LC-to-Galactic map as the ``e=0`` slice of the Kepler map.

    ``theta12`` is ``(t0,tE,u0,rho,q,s,alpha,piEN,piEE,g1,g2,g3)``.  A circular
    state has ``lom_szs=-g1/g3`` and ``lom_ar=1``; the two Laplace-Runge-Lenz
    outputs vanish identically and are dropped, leaving a square 12x12 map
    onto ``(t0,u0,q,ML,DL,DS,mu_N,mu_E,orbital_radi,cos_i,Om_NE,lam)``.
    """

    theta12 = jnp.asarray(theta12)
    g1, g3 = theta12[..., 9], theta12[..., 11]
    g3_den = _signed_safe(g3, jnp.finfo(theta12.dtype).tiny) if safe else g3
    szs = -g1 / g3_den
    theta14 = jnp.concatenate(
        (theta12, szs[..., None], jnp.ones_like(szs)[..., None]), axis=-1
    )
    out = _kepler_galactic_map(theta14, theta_star, v_earth, config=config, safe=safe)
    return jnp.concatenate((out[..., :9], out[..., 11:]), axis=-1)


class CircularGalacticPhysicalAdapter:
    """Map decoded circular-LOM light-curve values to Galactic physical values.

    Counterpart of :class:`KeplerGalacticPhysicalAdapter` for the circular
    ``q`` chart.  It owns the 12-dimensional LC-to-physical Jacobian, so a
    density provider sees only final ``(ML, DL, DS, mu_N, mu_E)``.
    """

    name = "circular_galactic_physical_adapter"
    kind = "galactic_physical"
    input_names = _GAPMOE_CIRCULAR_ORDER
    physical_output_names = _GALACTIC_PHYSICAL_NAMES + _CIRCULAR_ORBIT_NAMES

    def __init__(self, *, v_earth, theta_star_name="theta_star", config=None, orbit_adapter=None):
        if orbit_adapter is not None:
            if config is not None:
                raise ValueError("pass either orbit_adapter or config, not both")
            config = getattr(orbit_adapter, "config", None)
        v_earth = np.asarray(v_earth, dtype=float)
        if v_earth.shape != (2,) or not np.all(np.isfinite(v_earth)):
            raise ValueError("v_earth must be a finite (v_N, v_E) pair")
        if not isinstance(theta_star_name, str) or not theta_star_name:
            raise ValueError("theta_star_name must be a non-empty string")
        config = config or CircularQOrbitAdapterConfig()
        if not isinstance(config, CircularQOrbitAdapterConfig):
            raise TypeError("config must be a CircularQOrbitAdapterConfig")
        self.v_earth = tuple(float(value) for value in v_earth)
        self.theta_star_name = theta_star_name
        self.config = config
        self._kepler = config.to_kepler()
        self.required_model_names = tuple(self.input_names) + (theta_star_name,)
        self._jacobian_fn = jax.jit(jax.jacfwd(self._map_exact, argnums=0))
        self._safe_jacobian_fn = jax.jit(jax.jacfwd(self._map_safe, argnums=0))
        self._provenance = _runtime_provenance()

    def _map_exact(self, theta, theta_star):
        return _circular_galactic_map(
            theta, theta_star, self.v_earth, config=self._kepler, safe=False
        )

    def _map_safe(self, theta, theta_star):
        return _circular_galactic_map(
            theta, theta_star, self.v_earth, config=self._kepler, safe=True
        )

    def _theta(self, values):
        return jnp.stack([jnp.asarray(values[name]) for name in self.input_names], axis=-1)

    def _check(self, values):
        missing = [name for name in self.required_model_names if name not in values]
        if missing:
            raise ValueError(
                "circular Galactic adapter requires model values: " + ", ".join(missing)
            )

    @staticmethod
    def _support(out, theta, theta_star):
        pi_e = jnp.hypot(theta[..., 7], theta[..., 8])
        return (
            jnp.all(jnp.isfinite(out))
            & jnp.isfinite(theta_star) & (theta_star > 0.0)
            & (pi_e > jnp.finfo(theta.dtype).tiny)
            & (out[..., 3] > 0.0) & (out[..., 4] > 0.0) & (out[..., 5] > out[..., 4])
            & (out[..., 8] > 0.0) & (jnp.abs(out[..., 9]) <= 1.0)
        )

    def support_values(self, values: Mapping[str, Any]):
        self._check(values)
        theta = self._theta(values)
        theta_star = jnp.asarray(values[self.theta_star_name])
        return self._support(self._map_safe(theta, theta_star), theta, theta_star)

    def decode_values(self, values: Mapping[str, Any], *, safe=False):
        self._check(values)
        theta = self._theta(values)
        theta_star = jnp.asarray(values[self.theta_star_name])
        out = (self._map_safe if safe else self._map_exact)(theta, theta_star)
        jacobian = (self._safe_jacobian_fn if safe else self._jacobian_fn)(theta, theta_star)
        sign, logdet = jnp.linalg.slogdet(jacobian)
        valid = self._support(out, theta, theta_star) & jnp.isfinite(logdet) & (sign != 0.0)
        logdet = jnp.where(valid, logdet, -jnp.inf)
        derived = {
            name: out[..., index]
            for name, index in zip(self.physical_output_names, range(3, 12))
        }
        return derived, logdet

    def metadata(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "input_names": list(self.input_names),
            "required_model_names": list(self.required_model_names),
            "physical_output_names": list(self.physical_output_names),
            "v_earth": list(self.v_earth),
            "jacobian_convention": (
                "log|det d(t0,u0,q,ML,DL,DS,mu_N,mu_E,orbital_radi,cos_i,Om_NE,lam)/"
                "d(t0,tE,u0,rho,q,s,alpha,piEN,piEE,g1,g2,g3)|"
            ),
            "physical_mapper_owner": "moasarc",
            "provider_output_names": list(_GALACTIC_PHYSICAL_NAMES),
            "galactic_provider_role": "density_only",
            "configuration": self.config.metadata(),
            "provenance": dict(self._provenance),
        }


__all__ = [
    "CircularGalacticPhysicalAdapter",
    "CircularQOrbitAdapterConfig",
    "CircularQOrbitPhysicalAdapter",
    "CircularQOrbitState",
    "CircularOrbitAdapterConfig",
    "CircularOrbitPhysicalAdapter",
    "CircularOrbitState",
    "KeplerOrbitAdapterConfig",
    "KeplerNaturalOrbitAdapter",
    "KeplerOrbitPhysicalAdapter",
    "kepler_natural_mirror",
    "KeplerOrbitState",
    "KeplerGalacticPhysicalAdapter",
    "KeplerOrbitPrior",
    "OrbitPhysicalAdapterProtocol",
    "circular_gamma_from_ratios",
    "circular_orbit_scale_squared",
    "hmc_to_circular_log_abs_det_jacobian",
    "circular_gamma_from_q",
    "kepler_eccentricity_vector",
    "MB21333_DAYS_PER_YEAR",
    "MB21333_GRAVITATIONAL_CONSTANT",
    "MB21333_KAPPA",
    "MB21333_RHO_MAX",
]
