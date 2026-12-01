"""MOASARC-owned orbital primitives.

Adapted from lcbinint/python/lcbinint_jax/higher_order.py at 08c9e39.
Runtime dependencies are JAX/NumPy only; magnification engines do not own
these equations. Angles are radians, orbital rates day^-1.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

_PI = np.pi
_DEGREE_TO_RADIAN = _PI / 180.0
_RJD_ORIGIN = 2450000.0
_BRANCH_EPS = 1.0e-8
# ``x_axis_unscaled`` has units of angular-rate squared.  An absolute
# threshold in those units incorrectly turns slow but genuinely eccentric
# Kepler states into the circular pivot (OB171630 has e~8e-5 while
# |x_axis_unscaled|~4e-9).  The circular fallback is only for the numerical
# e=0 singularity, so its threshold must scale with the rate norm.
_KEPLER_ECCENTRICITY_REL_EPS = 1.0e-12


class OrbitalState(NamedTuple):
    """Projected two-body state in Einstein-radius units."""

    separation: jax.Array
    angle: jax.Array
    line_of_sight_separation: jax.Array
    valid: jax.Array


class KeplerReferenceState(NamedTuple):
    """Natural Kepler coordinates expressed at one reference epoch."""

    separation: jax.Array
    angle: jax.Array
    w1: jax.Array
    w2: jax.Array
    w3: jax.Array
    line_of_sight_ratio: jax.Array
    semimajor_axis_ratio: jax.Array


def _safe_sqrt(value):
    return jnp.sqrt(jnp.maximum(value, 0.0))


def _normalize(value):
    norm = _safe_sqrt(jnp.sum(value * value, axis=-1, keepdims=True))
    return value / jnp.where(norm > 0.0, norm, jnp.nan)


@jax.custom_jvp
def _solve_kepler(mean_anomaly, eccentricity):
    mean_anomaly = jnp.arctan2(jnp.sin(mean_anomaly), jnp.cos(mean_anomaly))
    eccentric_anomaly = mean_anomaly + .85 * eccentricity * jnp.sign(mean_anomaly)
    lower = jnp.full_like(mean_anomaly, -jnp.pi)
    upper = jnp.full_like(mean_anomaly, jnp.pi)

    def iteration(_, state):
        current, lower, upper = state
        residual = current - eccentricity * jnp.sin(current) - mean_anomaly
        lower = jnp.where(residual < 0, current, lower)
        upper = jnp.where(residual > 0, current, upper)
        derivative = 1.0 - eccentricity * jnp.cos(current)
        candidate = current - residual / derivative
        candidate = jnp.where((candidate >= lower) & (candidate <= upper),
                              candidate, (lower + upper) / 2)
        return candidate, lower, upper

    return jax.lax.fori_loop(0, 32, iteration, (eccentric_anomaly, lower, upper))[0]


@_solve_kepler.defjvp
def _solve_kepler_jvp(primals, tangents):
    mean, eccentricity = primals
    dmean, deccentricity = tangents
    anomaly = _solve_kepler(mean, eccentricity)
    # Differentiate the equation, not the iterations or their branch history.
    derivative = (dmean + jnp.sin(anomaly) * deccentricity) / (1 - eccentricity * jnp.cos(anomaly))
    return anomaly, derivative


def circular_orbital_motion(
    time,
    separation,
    angle,
    w1,
    w2,
    w3,
    reference_time,
):
    """Match lcbinint's circular 3-D lens-orbit parameterization."""

    time = jnp.asarray(time)
    inclined = w1 * w1 + w3 * w3 > _BRANCH_EPS**2
    w13 = jnp.sqrt(jnp.where(inclined, w1 * w1 + w3 * w3, 1.0))
    w123 = jnp.sqrt(jnp.where(inclined, w1*w1 + w2*w2 + w3*w3, 1.0))
    safe_w13 = jnp.where(inclined, w13, 1.0)
    w3_effective = jnp.maximum(w3, _BRANCH_EPS)
    inclined_frequency = w3_effective * w123 / safe_w13
    cos_inclination = jnp.clip(
        w2 * w3_effective / (safe_w13 * jnp.maximum(w123, _BRANCH_EPS)),
        -1.0,
        1.0,
    )
    inclination = jnp.where(inclined, jnp.arccos(cos_inclination), 0.0)
    phase0 = jnp.where(
        inclined,
        jnp.arctan2(-w1 * w123, w3_effective * safe_w13),
        0.0,
    )
    frequency = jnp.where(inclined, inclined_frequency, w2)

    cos_phase0 = jnp.cos(phase0)
    sin_phase0 = jnp.sin(phase0)
    cos_inclination = jnp.cos(inclination)
    sin_inclination = jnp.sin(inclination)
    denominator0 = _safe_sqrt(
        cos_phase0 * cos_phase0
        + cos_inclination * cos_inclination * sin_phase0 * sin_phase0
    )
    true_separation = separation / denominator0

    cos_angle0 = jnp.cos(angle)
    sin_angle0 = jnp.sin(angle)
    cos_node = (
        cos_phase0 * cos_angle0
        + cos_inclination * sin_angle0 * sin_phase0
    ) / denominator0
    sin_node = (
        cos_phase0 * sin_angle0
        - cos_inclination * cos_angle0 * sin_phase0
    ) / denominator0

    phase = frequency * (time - reference_time) + phase0
    cos_phase = jnp.cos(phase)
    sin_phase = jnp.sin(phase)
    denominator = _safe_sqrt(
        cos_phase * cos_phase
        + cos_inclination * cos_inclination * sin_phase * sin_phase
    )
    projected_separation = true_separation * denominator
    sin_angle = (
        cos_phase * sin_node + cos_inclination * sin_phase * cos_node
    ) / denominator
    cos_angle = (
        cos_phase * cos_node - cos_inclination * sin_phase * sin_node
    ) / denominator
    projected_angle = jnp.arctan2(sin_angle, cos_angle)
    line_of_sight = true_separation * sin_inclination * sin_phase
    valid = (
        jnp.isfinite(projected_separation)
        & jnp.isfinite(projected_angle)
        & (projected_separation > 0.0)
    )
    return OrbitalState(
        projected_separation,
        projected_angle,
        line_of_sight,
        valid,
    )


def kepler_orbital_motion(
    time,
    separation,
    angle,
    w1,
    w2,
    w3,
    line_of_sight_ratio,
    semimajor_axis_ratio,
    reference_time,
):
    """Match lcbinint's bound Kepler orbit defined by its reference state."""

    time = jnp.asarray(time)
    ar = semimajor_axis_ratio + _BRANCH_EPS
    szs = line_of_sight_ratio
    smix = 1.0 + szs * szs
    sqsmix = _safe_sqrt(smix)
    w11 = w1 * w1
    w22 = w2 * w2
    w33 = w3 * w3
    w12 = w11 + w22
    wt2 = w12 + w33
    arm1 = ar - 1.0
    arm2 = 2.0 * ar - 1.0
    mean_motion = _safe_sqrt(wt2 / arm2 / smix) / ar

    z_axis = _normalize(jnp.asarray((-szs * w2, szs * w1 - w3, w2)))
    x_axis_unscaled = jnp.asarray(
        (
            -ar * w11 + arm1 * w22 - arm2 * szs * w1 * w3 + arm1 * w33,
            -arm2 * w2 * (w1 + szs * w3),
            arm1 * szs * w12 - arm2 * w1 * w3 - ar * szs * w33,
        )
    )
    # At the circular, zero-rate pivot the Laplace--Runge--Lenz direction is
    # undefined even though the projected circular orbit is perfectly valid.
    # Choose a deterministic in-plane fallback instead of creating 0/0; the
    # fallback is selected with a finite denominator so reverse-mode AD also
    # remains finite at the exact e=0 point.
    x_norm_squared = jnp.sum(x_axis_unscaled * x_axis_unscaled)
    rate_scale = jnp.maximum(wt2, jnp.finfo(wt2.dtype).tiny)
    circular_threshold = (
        _KEPLER_ECCENTRICITY_REL_EPS * rate_scale
    ) ** 2
    has_eccentricity = x_norm_squared > circular_threshold
    x_norm_safe = _safe_sqrt(jnp.where(has_eccentricity,
                                       x_norm_squared, 1.0))
    x_norm = jnp.where(has_eccentricity,
                       x_norm_safe, 0.0)
    x_axis_candidate = x_axis_unscaled / x_norm_safe
    x_axis_fallback = jnp.asarray((1.0, 0.0, 0.0), dtype=x_axis_unscaled.dtype)
    x_axis = jnp.where(
        has_eccentricity[..., None],
        x_axis_candidate,
        x_axis_fallback,
    )
    eccentricity = x_norm / (ar * sqsmix * jnp.maximum(wt2, _BRANCH_EPS))
    y_axis = jnp.cross(z_axis, x_axis)

    conu = (x_axis[0] + x_axis[2] * szs) / sqsmix
    cos_e0 = jnp.clip(
        (conu + eccentricity) / (1.0 + eccentricity * conu),
        -1.0,
        1.0,
    )
    sign = jnp.where(y_axis[0] + y_axis[2] * szs > 0.0, 1.0, -1.0)
    sin_e0_squared = jnp.maximum(1.0 - cos_e0 * cos_e0, 0.0)
    sin_e0_safe = _safe_sqrt(jnp.where(
        sin_e0_squared > _BRANCH_EPS**2, sin_e0_squared, 1.0
    ))
    sin_e0 = jnp.where(
        sin_e0_squared > _BRANCH_EPS**2, sin_e0_safe, 0.0
    ) * sign
    # atan2 is regular at (sin_e0, cos_e0)=(0,1), whereas arccos has an
    # infinite derivative at the circular limit.
    e0 = jnp.arctan2(sin_e0, cos_e0)
    time_periapsis = reference_time - (
        e0 - eccentricity * sin_e0
    ) / mean_motion
    semimajor_axis = ar * separation * sqsmix

    mean_anomaly = mean_motion * (time - time_periapsis)
    eccentric_anomaly = _solve_kepler(mean_anomaly, eccentricity)
    r0 = semimajor_axis * (jnp.cos(eccentric_anomaly) - eccentricity)
    r1 = (
        semimajor_axis
        * _safe_sqrt(1.0 - eccentricity * eccentricity)
        * jnp.sin(eccentric_anomaly)
    )
    position = r0[..., None] * x_axis + r1[..., None] * y_axis
    projected_separation = _safe_sqrt(
        position[..., 0] * position[..., 0]
        + position[..., 1] * position[..., 1]
    )
    projected_angle = angle + jnp.arctan2(position[..., 1], position[..., 0])
    valid_geometry = (
        jnp.isfinite(mean_motion)
        & (mean_motion > 0.0)
        & jnp.all(jnp.isfinite(z_axis))
        & jnp.isfinite(x_norm)
        & (x_norm >= 0.0)
        & jnp.isfinite(eccentricity)
        & (eccentricity >= 0.0)
        & (eccentricity < 1.0)
        & (semimajor_axis_ratio > 0.5)
    )
    valid = (
        valid_geometry
        & jnp.isfinite(projected_separation)
        & jnp.isfinite(projected_angle)
        & (projected_separation > 0.0)
    )
    return OrbitalState(
        jnp.where(valid, projected_separation, jnp.nan),
        jnp.where(valid, projected_angle, jnp.nan),
        jnp.where(valid, position[..., 2], jnp.nan),
        valid,
    )


@jax.jit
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
    """Express a natural Kepler state at a different reference epoch.

    The natural block is defined in the instantaneous projected-separation
    frame: ``r = separation * (1, 0, line_of_sight_ratio)`` and
    ``v = separation * (w1, w2, w3)``.  The returned ``angle`` is the sky
    binary-axis angle at ``to_epoch``; consequently this converts both the
    light-curve ``(s, alpha)`` block and ``(g1,g2,g3,r_s,a_s)`` together.

    This is intentionally a coordinate conversion, not a new dynamical
    model.  It is used at integration boundaries such as legacy chains whose
    LOM state was stored at ``t0`` while a current target uses a fixed
    ``MicrolensModel.t_ref``.  The returned values are JAX arrays and the
    derivative of the propagated position is obtained from the same Kepler
    kernel used by :func:`kepler_orbital_motion`.
    """

    import jax

    separation = jnp.asarray(separation)
    angle = jnp.asarray(angle)
    w1 = jnp.asarray(w1)
    w2 = jnp.asarray(w2)
    w3 = jnp.asarray(w3)
    line_of_sight_ratio = jnp.asarray(line_of_sight_ratio)
    semimajor_axis_ratio = jnp.asarray(semimajor_axis_ratio)
    from_epoch = jnp.asarray(from_epoch)
    to_epoch = jnp.asarray(to_epoch)

    def position_at(time):
        state = kepler_orbital_motion(
            time,
            separation,
            angle,
            w1,
            w2,
            w3,
            line_of_sight_ratio,
            semimajor_axis_ratio,
            from_epoch,
        )
        phase = state.angle - angle
        return jnp.stack(
            (
                state.separation * jnp.cos(phase),
                state.separation * jnp.sin(phase),
                state.line_of_sight_separation,
            )
        )

    position = position_at(to_epoch)
    velocity = jax.jacfwd(position_at)(to_epoch)
    projected = _safe_sqrt(position[0] ** 2 + position[1] ** 2)
    projected_squared = jnp.maximum(projected ** 2, jnp.finfo(projected.dtype).tiny)
    new_angle = angle + jnp.arctan2(position[1], position[0])
    new_w1 = (position[0] * velocity[0] + position[1] * velocity[1]) / projected_squared
    new_w2 = (position[0] * velocity[1] - position[1] * velocity[0]) / projected_squared
    new_w3 = velocity[2] / projected
    new_line_of_sight_ratio = position[2] / projected
    # The orbit kernel uses ar_eff = lom_ar + _BRANCH_EPS internally.  Carry
    # that convention through the conversion so a round trip is exact at the
    # numerical level of the native/reference implementation.
    semimajor_axis = (
        (semimajor_axis_ratio + _BRANCH_EPS)
        * separation
        * _safe_sqrt(1.0 + line_of_sight_ratio ** 2)
    )
    new_semimajor_axis_ratio = semimajor_axis / _safe_sqrt(
        jnp.sum(position * position)
    ) - _BRANCH_EPS
    return KeplerReferenceState(
        projected,
        new_angle,
        new_w1,
        new_w2,
        new_w3,
        new_line_of_sight_ratio,
        new_semimajor_axis_ratio,
    )


def _sky_basis(ra_degrees, dec_degrees):
    ra = ra_degrees * _DEGREE_TO_RADIAN
    dec = dec_degrees * _DEGREE_TO_RADIAN
    event = jnp.asarray(
        (jnp.cos(ra) * jnp.cos(dec), jnp.sin(ra) * jnp.cos(dec), jnp.sin(dec))
    )
    east = jnp.asarray((-jnp.sin(ra), jnp.cos(ra), 0.0))
    north = jnp.cross(event, east)
    return event, north, east


def terrestrial_parallax_offsets(
    time,
    pi_en,
    pi_ee,
    ra_degrees,
    dec_degrees,
    latitude_degrees,
    longitude_degrees,
):
    """Return the native geocentric observatory correction."""

    earth_radius_au = 4.2635212e-5
    sidereal_degrees_per_day = 360.98564736629
    time = jnp.asarray(time)
    latitude = latitude_degrees * _DEGREE_TO_RADIAN
    longitude = longitude_degrees * _DEGREE_TO_RADIAN
    julian_date = time + jnp.where(time < _RJD_ORIGIN, _RJD_ORIGIN, 0.0)
    gmst = (
        280.46061837
        + sidereal_degrees_per_day * (julian_date - 2451545.0)
    ) * _DEGREE_TO_RADIAN
    hour_angle = gmst + longitude
    telescope = earth_radius_au * jnp.stack(
        (
            jnp.cos(latitude) * jnp.cos(hour_angle),
            jnp.cos(latitude) * jnp.sin(hour_angle),
            jnp.broadcast_to(jnp.sin(latitude), time.shape),
        ),
        axis=-1,
    )
    _, north, east = _sky_basis(ra_degrees, dec_degrees)
    projected_north = -jnp.sum(telescope * north, axis=-1)
    projected_east = -jnp.sum(telescope * east, axis=-1)
    return (
        pi_en * projected_north + pi_ee * projected_east,
        -pi_ee * projected_north + pi_en * projected_east,
    )


def space_parallax_offsets(
    time,
    pi_en,
    pi_ee,
    ra_degrees,
    dec_degrees,
    ephemeris_time,
    position=None,
):
    """Return native/VBM-compatible satellite parallax offsets.

    Pass either ``(ephemeris_time, position)`` with Cartesian AU coordinates,
    or pass a native/VBM-style ``(N, 4)`` table as ``ephemeris_time`` with
    columns ``JD, RA_deg, Dec_deg, distance_AU``.
    """

    time = jnp.asarray(time)
    query_time = time + jnp.where(time < _RJD_ORIGIN, _RJD_ORIGIN, 0.0)
    ephemeris_time = jnp.asarray(ephemeris_time)
    if position is None:
        table = ephemeris_time
        if table.ndim != 2 or table.shape[1] != 4:
            raise ValueError("space ephemeris table must have shape (N, 4)")
        ephemeris_time = table[:, 0]
        satellite_ra = table[:, 1] * _DEGREE_TO_RADIAN
        satellite_dec = table[:, 2] * _DEGREE_TO_RADIAN
        distance = table[:, 3]
        along_equator = distance * jnp.cos(satellite_dec) * jnp.cos(satellite_ra)
        along_quad = distance * jnp.cos(satellite_dec) * jnp.sin(satellite_ra)
        along_north = distance * jnp.sin(satellite_dec)
        cos_obliquity = 0.9174820003578725
        sin_obliquity = 0.3977772982704228
        position = jnp.stack(
            (
                along_equator,
                along_quad * cos_obliquity + along_north * sin_obliquity,
                -along_quad * sin_obliquity + along_north * cos_obliquity,
            ),
            axis=-1,
        )
    else:
        position = jnp.asarray(position)
    # Fixed observation epochs use the native Cartesian linear convention.
    upper = jnp.clip(jnp.searchsorted(ephemeris_time, query_time, side='right'), 1, len(ephemeris_time)-1)
    lower = upper-1
    weight = ((query_time-ephemeris_time[lower])/(ephemeris_time[upper]-ephemeris_time[lower]))[...,None]
    interpolated = position[lower] + weight*(position[upper]-position[lower])
    cos_obliquity = 0.9174820003578725
    sin_obliquity = 0.3977772982704228
    ra = ra_degrees * _DEGREE_TO_RADIAN
    dec = dec_degrees * _DEGREE_TO_RADIAN
    object_direction = jnp.asarray(
        (
            jnp.cos(ra) * jnp.cos(dec),
            jnp.sin(ra) * jnp.cos(dec) * cos_obliquity
            + jnp.sin(dec) * sin_obliquity,
            -jnp.sin(ra) * jnp.cos(dec) * sin_obliquity
            + jnp.sin(dec) * cos_obliquity,
        )
    )
    north_2000 = jnp.asarray((0.0, sin_obliquity, cos_obliquity))
    radial = _normalize(
        -north_2000
        + object_direction * jnp.sum(north_2000 * object_direction)
    )
    tangential = jnp.cross(radial, object_direction)
    radial_projection = jnp.sum(interpolated * radial, axis=-1)
    tangential_projection = jnp.sum(interpolated * tangential, axis=-1)
    tau = pi_en * radial_projection + pi_ee * tangential_projection
    beta = pi_en * tangential_projection - pi_ee * radial_projection
    valid = (query_time >= ephemeris_time[0]) & (
        query_time <= ephemeris_time[-1]
    )
    return jnp.where(valid, tau, jnp.nan), jnp.where(valid, beta, jnp.nan)


def _keplerian_position(time, reference_time, period, eccentricity, periapsis):
    mean_anomaly = 2.0 * _PI / period * (time - reference_time) + periapsis
    eccentric_anomaly = _solve_kepler(mean_anomaly, eccentricity)
    return jnp.stack(
        (
            jnp.cos(eccentric_anomaly) - eccentricity,
            _safe_sqrt(1.0 - eccentricity * eccentricity)
            * jnp.sin(eccentric_anomaly),
        ),
        axis=-1,
    )


def xallarap_offsets(
    time,
    *,
    mode,
    xi_1,
    xi_2,
    reference_time,
    period=1.0,
    eccentricity=0.0,
    periapsis=0.0,
    w1=0.0,
    w2=0.0,
    w3=0.0,
    line_of_sight_ratio=0.0,
    semimajor_axis_ratio=1.0,
    inclination=0.0,
):
    """Return native-convention xallarap offsets in ``(tau, beta)``."""

    time = jnp.asarray(time)
    if mode in ("circular_elements", "orbital_elements"):
        active_eccentricity = (
            0.0 if mode == "circular_elements" else eccentricity
        )
        if mode == 'circular_elements':
            phase = 2.0 * _PI / period * (time-reference_time) + periapsis
            position = jnp.stack((jnp.cos(phase),jnp.sin(phase)),axis=-1)
            e0 = periapsis
        else:
            position = _keplerian_position(time, reference_time, period, active_eccentricity, periapsis)
            e0 = _solve_kepler(jnp.asarray(periapsis), active_eccentricity)
        position0 = jnp.stack((jnp.cos(e0)-active_eccentricity,
                              jnp.sqrt(1.0-active_eccentricity**2)*jnp.sin(e0)))
        rate = (2.0 * _PI / period) / (1.0 - active_eccentricity * jnp.cos(e0))
        velocity0 = jnp.stack((-jnp.sin(e0),
                              jnp.sqrt(1.0 - active_eccentricity**2) * jnp.cos(e0))) * rate
        deviation = (
            position - position0 - (time - reference_time)[..., None] * velocity0
        )
        displacement0 = jnp.sin(inclination) * deviation[..., 0]
        displacement1 = deviation[..., 1]
        return (
            xi_1 * displacement0 + xi_2 * displacement1,
            xi_2 * displacement0 - xi_1 * displacement1,
        )
    # Orbit scale/rotation is linear in xi_1,xi_2. Evaluate a unit orbit to
    # avoid the polar-coordinate singularity (and NaN AD) at zero amplitude.
    if mode == "circular_velocity":
        state = circular_orbital_motion(
            time, 1.0, 0.0, w1, w2, w3, reference_time
        )
    elif mode == "kepler_velocity":
        state = kepler_orbital_motion(
            time,
            1.0,
            0.0,
            w1,
            w2,
            w3,
            line_of_sight_ratio,
            semimajor_axis_ratio,
            reference_time,
        )
    elif mode in ("none", None):
        return jnp.zeros_like(time), jnp.zeros_like(time)
    else:
        raise ValueError(f"unsupported xallarap mode: {mode!r}")
    dx = state.separation * jnp.cos(state.angle)
    dy = state.separation * jnp.sin(state.angle)
    return xi_1*dx-xi_2*dy, xi_2*dx+xi_1*dy
