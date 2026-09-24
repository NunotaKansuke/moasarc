"""Physical circular-orbit adapter for the reusable orbit charts.

The velocity-stereographic chart owns only the sampler-coordinate change of
variables.  This module owns the event/context-dependent part of the old
MB21333 circular HMC map: converting the old ratio block, ``theta_star``, and
parallax into a physical ``gamma=(g1,g2,g3)`` vector and the ordered circular
GAPMOE light-curve vector.

No theta-star relation is inferred here.  A caller supplies the realized
``theta_star`` (including whatever stochastic scatter its model samples), and
the adapter preserves it unchanged.  Likewise, the GAPMOE physical
light-curve Jacobian remains owned by the GAPMOE parameter type; the adapter
reports only the Jacobian of ``gamma`` with respect to the old orbit block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from .orbit import (
    DSRawConfig,
    VelocityStereographicOrbitChart,
    _as_float_array,
    _finite_scalar,
    _permutation,
    _branch_sign,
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
    not add a theta-star term or GAPMOE's LC-to-physical Jacobian.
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
    """Connect an old orbit chart to physical gamma and GAPMOE LC values.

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
        does *not* include the chart Jacobian or GAPMOE's physical LC-to-model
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
        """Pack values in GAPMOE's circular light-curve order.

        The returned vector contains ``(t0,tE,u0,rho,q,s,alpha,piEN,piEE,
        g1,g2,g3)`` by default.  It is an interface vector, not a sampler
        vector; the GAPMOE parameter type remains responsible for mapping it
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
        """Delegate the GAPMOE LC-to-physical map without owning its Jacobian.

        ``physical_mapper`` may be a callable accepting ``(lc, context)`` or a
        GAPMOE-like object exposing ``to_physical``.  The returned value is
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
        valid = (sign != 0.0) & jnp.isfinite(logdet)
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

    def compose_new_target(self, physical_target: Callable[[CircularOrbitState], Any]):
        """Build a target hook with chart and gamma Jacobians added once.

        ``physical_target`` receives the complete decoded state and must own
        only the physical likelihood/prior and any GAPMOE LC-to-physical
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
            "kind": "circular_physical_adapter",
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
            "provenance": self.chart.metadata()["provenance"],
        }


__all__ = [
    "CircularOrbitAdapterConfig",
    "CircularOrbitPhysicalAdapter",
    "CircularOrbitState",
    "circular_gamma_from_ratios",
    "circular_orbit_scale_squared",
    "hmc_to_circular_log_abs_det_jacobian",
    "MB21333_DAYS_PER_YEAR",
    "MB21333_GRAVITATIONAL_CONSTANT",
    "MB21333_KAPPA",
    "MB21333_RHO_MAX",
]
