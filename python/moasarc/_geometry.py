"""Prepared physical geometry, owned entirely by moasarc.

Native boundary order is x,y,rho,q,s in the VBM centre-of-mass frame.
Observation-dependent parallax coefficients are prepared once in float64.
Repeated evaluation contains only JAX array arithmetic and orbital solves.
"""
from functools import lru_cache
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from . import _orbits

BASE = ('t0', 'tE', 'u0', 'alpha', 's', 'q', 'rho')
_AU_LIGHT_TRAVEL_DAYS = 0.005775518331436995


class ParallaxReferenceState(NamedTuple):
    """Point-lens coordinates expressed at a new parallax reference epoch.

    ``frame_rotation`` is the rotation applied to the ``(tau, beta)`` plane
    while changing reference epochs.  It is normally invisible: ``alpha``
    already includes the corresponding rotation.  A caller that also carries
    a Kepler orbit must apply the same rotation to the orbit-frame angle after
    rebasing the orbital state, so the two reference changes remain composed
    rather than silently mixing coordinate frames.
    """

    t0: float
    tE: float
    u0: float
    alpha: float
    piEN: float
    piEE: float
    frame_rotation: float


@jax.custom_jvp
def _fixed_observation_times(times):
    return times


def _fixed_observation_times_jvp(primals, tangents):
    if not isinstance(tangents[0], jax.custom_derivatives.SymbolicZero):
        raise ValueError('prepared parallax supports parameter derivatives, not observation-time derivatives')
    return primals[0], jnp.zeros_like(primals[0])


_fixed_observation_times.defjvp(_fixed_observation_times_jvp, symbolic_zeros=True)


@lru_cache(maxsize=1)
def _earth_table():
    from importlib.resources import files
    rows = []
    active = False
    with files('moasarc').joinpath('data/earth_orbital_parallax_table.txt').open() as stream:
        for line in stream:
            if line.strip().startswith('$$SOE'):
                active = True
                continue
            if line.strip().startswith('$$EOE'):
                break
            if active:
                fields = line.split(',')
                rows.append([float(fields[i]) for i in (0,2,3,4,5,6,7)])
    table = np.asarray(rows, dtype=np.float64)
    if len(table) < 2 or not np.isfinite(table).all() or not np.all(np.diff(table[:,0]) > 0):
        raise ValueError('invalid bundled Earth ephemeris')
    table.setflags(write=False)
    return table


@lru_cache(maxsize=16)
def _annual_basis(times, ra, dec, reference):
    # The bundled Horizons table preserves the existing HJD-like convention.
    # Windowing and all ephemeris interpolation occur only during preparation.
    table = _earth_table()
    origin = 2450000.0 if reference < 2450000.0 else 0.0
    observation = np.r_[np.asarray(times)+origin, reference+origin]
    lower, upper = observation.min()-.01, observation.max()+.01
    if lower < table[0,0] or upper > table[-1,0]:
        raise ValueError('observation/reference times outside bundled Earth ephemeris')
    lo = max(0, np.searchsorted(table[:,0],lower)-1)
    hi = min(len(table),np.searchsorted(table[:,0],upper)+1)
    selected = jnp.asarray(table[lo:hi])
    ra, dec = np.deg2rad([ra, dec])
    direction = jnp.asarray([np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)])
    north = np.array([-np.cos(ra)*np.sin(dec), -np.sin(ra)*np.sin(dec), np.cos(dec)])
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    basis = jnp.asarray(np.stack([-north, -east], axis=1))
    def project(observation, table):
        def interpolate(t):
            # Preserve the existing C++ geometry's linear position/velocity
            # interpolation. These times are fixed, never differentiated.
            hi = jnp.clip(jnp.searchsorted(table[:,0], t, side='right'), 1, len(table)-1)
            lo = hi-1
            weight = ((t-table[lo,0])/(table[hi,0]-table[lo,0]))[:,None]
            state = table[lo,1:] + weight*(table[hi,1:]-table[lo,1:])
            return state[:,:3], state[:,3:]
        emit = observation
        for _ in range(5):
            pos, _ = interpolate(emit)
            emit = observation - (pos @ direction) * 0.005775518331436995
        pos, vel = interpolate(emit)
        return (pos[:-1]-pos[-1]-(observation[:-1]-observation[-1])[:,None]*vel[-1]) @ basis
    result = np.asarray(jax.jit(project)(jnp.asarray(observation), selected))
    result.setflags(write=False)
    return result


def _annual_reference_displacement(time, ra_deg, dec_deg, reference, *, tangent=False,
                                   reference_velocity=False):
    """Evaluate one prepared-table displacement without starting a JAX trace."""

    table = _earth_table()
    origin = 2450000.0 if reference < 2450000.0 else 0.0
    observation = float(time) + origin
    reference_observation = float(reference) + origin
    if (
        observation < table[0, 0]
        or observation > table[-1, 0]
        or reference_observation < table[0, 0]
        or reference_observation > table[-1, 0]
    ):
        raise ValueError("observation/reference times outside bundled Earth ephemeris")

    def interpolate(query, *, with_slope=False):
        upper = int(np.searchsorted(table[:, 0], query, side="right"))
        upper = min(max(upper, 1), len(table) - 1)
        lower = upper - 1
        width = table[upper, 0] - table[lower, 0]
        weight = (query - table[lower, 0]) / width
        delta = table[upper, 1:] - table[lower, 1:]
        state = table[lower, 1:] + weight * delta
        return (state, delta[:3] / width) if with_slope else state

    ra, dec = np.deg2rad((float(ra_deg), float(dec_deg)))
    direction = np.asarray(
        (np.cos(ra) * np.cos(dec), np.sin(ra) * np.cos(dec), np.sin(dec)),
        dtype=float,
    )
    north = np.asarray(
        (-np.cos(ra) * np.sin(dec), -np.sin(ra) * np.sin(dec), np.cos(dec)),
        dtype=float,
    )
    east = np.asarray((-np.sin(ra), np.cos(ra), 0.0), dtype=float)
    basis = np.stack((-north, -east), axis=1)

    def emission_time(query):
        emit = float(query)
        rate = 1.0
        for _ in range(5):
            state, slope = interpolate(emit, with_slope=True)
            emit = query - float(state[:3] @ direction) * _AU_LIGHT_TRAVEL_DAYS
            rate = 1.0 - float(slope @ direction) * rate * _AU_LIGHT_TRAVEL_DAYS
        return emit, rate

    emit_ref, rate = emission_time(reference_observation)
    reference_state, slope = interpolate(emit_ref, with_slope=True)
    if reference_velocity:
        return -(reference_state[3:] @ basis)
    if tangent:
        # Derivative of the actual interpolated, light-time-corrected annual
        # displacement, including its legacy subtracted Horizons velocity.
        return (slope * rate - reference_state[3:]) @ basis
    position = interpolate(emission_time(observation)[0])
    projected = position[:3] @ basis
    projected_reference = reference_state[:3] @ basis
    projected_velocity = reference_state[3:] @ basis
    return projected - projected_reference - (
        observation - reference_observation
    ) * projected_velocity


def _observer_tangent(site, reference, ra_deg, dec_deg):
    """Value and slope of the old Earth-frame offset at a spacecraft epoch."""
    if site is None:
        return np.zeros(2), np.zeros(2)
    if getattr(site, "kind", None) != "space":
        raise ValueError("reference observer must be a spacecraft Site or None (Earth)")
    table = site.table
    jd = reference if reference >= 2450000 else reference + 2450000
    if len(table) < 2 or not table[0, 0] <= jd <= table[-1, 0]:
        raise ValueError("reference epoch outside spacecraft ephemeris")
    hi = np.clip(np.searchsorted(table[:, 0], jd, side="right"), 1, len(table)-1)
    epochs = table[hi-1:hi+1, 0]
    # The spacecraft offset is linear in Cartesian position on this segment.
    sat_ra, sat_dec = np.deg2rad(table[hi-1:hi+1, 1:3]).T
    cartesian = table[hi-1:hi+1, 3, None] * np.column_stack((
        np.cos(sat_dec) * np.cos(sat_ra), np.cos(sat_dec) * np.sin(sat_ra), np.sin(sat_dec)))
    ra, dec = np.deg2rad([ra_deg, dec_deg])
    minus_north = [np.cos(ra)*np.sin(dec), np.sin(ra)*np.sin(dec), -np.cos(dec)]
    minus_east = [np.sin(ra), -np.cos(ra), 0.]
    offsets = cartesian @ np.array([minus_north, minus_east]).T
    velocity = (offsets[1] - offsets[0]) / (epochs[1] - epochs[0])
    position = offsets[0] + (jd - epochs[0]) * velocity
    velocity += _annual_reference_displacement(reference, ra_deg, dec_deg, reference, tangent=True)
    return position, velocity


def parallax_reference_velocity(site, reference, ra_deg, dec_deg):
    """Reference velocity along positive north and east, in AU per year."""
    earth = _annual_reference_displacement(
        reference, ra_deg, dec_deg, reference, reference_velocity=True,
    )
    _, offset_tangent = _observer_tangent(site, reference, ra_deg, dec_deg)
    return tuple(map(float, 365.25 * (earth - offset_tangent)))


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
    """Convert between reference epochs and observers (None denotes Earth).

    The legacy VBMicrolensing convention used by the old Kepler chains takes
    the parallax linearization point to be the sampled ``t0``.  moasarc's
    prepared geometry uses one fixed ``MicrolensModel.t_ref`` so that
    ephemeris coefficients are immutable inside HMC.  The two conventions are
    related by an exact affine change of the rectilinear trajectory:

    ``E(t; from) - E(t; to)`` is affine in time because each reference removes
    the position and velocity at its own epoch.  The affine residual is rotated
    back into the canonical ``(tau, beta)`` form, which transforms all six
    physical values ``(t0,tE,u0,alpha,piEN,piEE)`` together.

    This is an integration-boundary conversion and therefore uses the same
    bundled ephemeris and ICRS sky basis as :class:`PreparedGeometry`.  It is
    deliberately host-side; the returned values are constants used to seed or
    import a target, not a posterior operation.
    """

    values = np.asarray(
        (t0, tE, u0, alpha, piEN, piEE, from_epoch, to_epoch, ra_deg, dec_deg),
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("parallax reference conversion requires finite values")
    t0, tE, u0, alpha, piEN, piEE, from_epoch, to_epoch, ra_deg, dec_deg = values
    if tE <= 0.0:
        raise ValueError("tE must be positive")
    if not (-90.0 <= dec_deg <= 90.0):
        raise ValueError("dec_deg must be in [-90, 90]")
    if from_epoch == to_epoch and from_observer is to_observer:
        return ParallaxReferenceState(
            float(t0), float(tE), float(u0), float(alpha),
            float(piEN), float(piEE), 0.0,
        )

    # E(time; reference) is the two-column projected displacement used by the
    # prepared model.  At ``from`` the old displacement is zero, so the
    # difference old-minus-new is -E(from; to).  At ``to`` it is E(to; from).
    if from_epoch == to_epoch:
        difference_at_from = np.zeros(2)
        difference_slope = np.zeros(2)
    else:
        difference_at_from = -_annual_reference_displacement(from_epoch, ra_deg, dec_deg, to_epoch)
        difference_at_to = _annual_reference_displacement(to_epoch, ra_deg, dec_deg, from_epoch)
        difference_slope = (difference_at_to - difference_at_from) / (to_epoch - from_epoch)
    old_pos, old_vel = _observer_tangent(from_observer, from_epoch, ra_deg, dec_deg)
    new_pos, new_vel = _observer_tangent(to_observer, to_epoch, ra_deg, dec_deg)
    difference_at_from += new_pos + (from_epoch - to_epoch) * new_vel - old_pos
    difference_slope += new_vel - old_vel

    parallax_matrix = np.asarray(
        ((piEN, piEE), (-piEE, piEN)), dtype=float
    )
    old_base_velocity = np.asarray((1.0 / tE, 0.0), dtype=float)
    residual_velocity = old_base_velocity + parallax_matrix @ difference_slope
    speed = float(np.linalg.norm(residual_velocity))
    if not np.isfinite(speed) or speed <= 0.0:
        raise ValueError("parallax reference conversion produced zero trajectory speed")

    # Rotate the affine residual so its velocity is +tau.  With this choice,
    # R(q) v = (|v|, 0), and the new alpha is alpha-q.
    frame_rotation = float(-np.arctan2(residual_velocity[1], residual_velocity[0]))
    cosine = np.cos(frame_rotation)
    sine = np.sin(frame_rotation)
    rotation = np.asarray(((cosine, -sine), (sine, cosine)))
    rotated_velocity = rotation @ residual_velocity
    new_tE = 1.0 / speed

    difference_at_to = difference_at_from + difference_slope * (to_epoch - from_epoch)
    old_base_at_to = np.asarray(((to_epoch - t0) / tE, u0), dtype=float)
    rotated_base_at_to = rotation @ (
        old_base_at_to + parallax_matrix @ difference_at_to
    )
    new_t0 = to_epoch - rotated_base_at_to[0] * new_tE
    new_u0 = rotated_base_at_to[1]

    new_parallax_matrix = rotation @ parallax_matrix
    # The product must remain in the (piEN, piEE) complex-multiplication
    # family.  Taking these entries rather than re-deriving signs makes the
    # convention explicit and gives a direct numerical invariant to test.
    new_piEN = float(new_parallax_matrix[0, 0])
    new_piEE = float(new_parallax_matrix[0, 1])
    if not np.allclose(
        new_parallax_matrix,
        np.asarray(((new_piEN, new_piEE), (-new_piEE, new_piEN))),
        rtol=0.0,
        atol=2.0e-14,
    ):
        raise RuntimeError("parallax reference rotation left its coordinate family")
    new_alpha = float(alpha - frame_rotation)
    new_alpha = float((new_alpha + np.pi) % (2.0 * np.pi) - np.pi)
    result = ParallaxReferenceState(
        float(new_t0),
        float(new_tE),
        float(new_u0),
        new_alpha,
        new_piEN,
        new_piEE,
        frame_rotation,
    )
    if not np.all(np.isfinite(result)):
        raise ValueError("parallax reference conversion produced non-finite values")
    return result


def evaluate_lens_orbit(times, values, model):
    """Evaluate a non-static lens using the standard physical parameters."""
    args = (times, values['s'], values['alpha'], values['g1'], values['g2'], values['g3'])
    if model.orbital_motion == 'circular':
        return _orbits.circular_orbital_motion(*args, model.t_ref)
    return _orbits.kepler_orbital_motion(*args, values['lom_szs'], values['lom_ar'], model.t_ref)


def geometry_parameters(model, *, point=False):
    """Physical inputs required by the trajectory, independent of the data."""
    if model.lens == "single":
        names = ["t0", "tE", "u0"]
        if model.source == "binary":
            if model.xallarap == "none" or model.source_orbit_coordinates == "trajectory_offset":
                names += ["t0_2", "u0_2"]
            if model.xallarap != "none":
                names += ["source_mass_ratio"]
            if not point:
                names += ["rho1", "rho2"]
            names += ["flux_ratio"]
        elif not point:
            names += ["rho"]
    else:
        names = list(BASE)
    if model.parallax:
        names += ['piEN', 'piEE']
    if model.orbital_motion != 'static':
        names += ['g1', 'g2', 'g3']
        if model.orbital_motion == 'kepler':
            names += ['lom_szs', 'lom_ar']
    if model.xallarap != 'none':
        if model.source_orbit_coordinates != "trajectory_offset":
            names += ['xi_1', 'xi_2']
        if model.xallarap in ('circular_elements', 'orbital_elements'):
            names += ['period_xa', 'inc_xa', 'peri_xa']
            if model.xallarap == 'orbital_elements':
                names += ['ecc_xa']
        else:
            names += ['w1', 'w2', 'w3']
            if model.xallarap == 'kepler_velocity':
                names += ['xa_szs', 'xa_ar']
    return tuple(names)


class PreparedGeometry:
    def __init__(self, model, *, times=None, sky=None, site=None, reference_observer=None, point=False):
        if model.lens != 'single' and (model.lens != 'binary' or model.source != 'single'):
            raise NotImplementedError('geometry bridge currently requires binary lens and single source')
        self.model = model
        self.names = geometry_parameters(model, point=point)
        self.reference_observer = reference_observer
        self.offsets = None
        self.times = None
        if model.parallax:
            if sky is None or times is None:
                raise ValueError('parallax requires Event.sky and fixed observation times')
            t = np.asarray(times, dtype=np.float64)
            self.times = jnp.asarray(t)
            displacement = np.array(_annual_basis(tuple(t), sky.ra_deg, sky.dec_deg, model.t_ref), copy=True)
            if site is not None and site.kind == 'space':
                if len(site.table) < 2:
                    raise ValueError('space parallax requires at least two ephemeris rows')
                absolute = t + np.where(t < 2450000.0, 2450000.0, 0.0)
                if absolute.min() < site.table[0, 0] or absolute.max() > site.table[-1, 0]:
                    raise ValueError('observation times outside space ephemeris')
                a, b = _orbits.space_parallax_offsets(self.times, 1., 0., sky.ra_deg, sky.dec_deg, site.table)
                displacement += np.column_stack([a, b])
            elif model.terrestrial:
                if site is None or site.lat_deg is None or site.lon_deg is None:
                    raise ValueError('terrestrial parallax requires a positioned ground Site')
                a, b = _orbits.terrestrial_parallax_offsets(self.times, 1., 0., sky.ra_deg, sky.dec_deg, site.lat_deg, site.lon_deg)
                displacement += np.column_stack([a, b])
            if reference_observer is not None:
                pos, vel = _observer_tangent(reference_observer, model.t_ref, sky.ra_deg, sky.dec_deg)
                displacement -= pos + (t - model.t_ref)[:, None] * vel
            self.offsets = jnp.asarray(displacement)
        self.evaluate = jax.jit(self._evaluate)

    def pack(self, values):
        missing = set(self.names) - values.keys()
        if missing:
            raise ValueError('missing geometry parameters: ' + ', '.join(sorted(missing)))
        packed = tuple(jnp.asarray(values[n], dtype=jnp.float64) for n in self.names)
        if any(value.ndim != 0 for value in packed):
            raise ValueError('geometry parameters must be scalars; use vmap for model batches')
        return packed

    def _evaluate(self, times, *theta):
        p = dict(zip(self.names, theta))
        m = self.model
        if self.offsets is not None:
            times = _fixed_observation_times(times)
        pair = m.source == 'binary'
        t0, u0 = p['t0'], p['u0']
        xa = m.xallarap != 'none'
        if xa and m.source_orbit_coordinates == 'trajectory_offset':
            # Convert the two tangent tracks to the barycentre and primary offset.
            ratio = p['source_mass_ratio']
            weight = ratio/(1+ratio)
            xi1 = weight*(p['t0_2']-t0)/p['tE']
            xi2 = weight*(u0-p['u0_2'])
            t0 = t0 + weight*(p['t0_2']-t0)
            u0 = u0 - xi2
        elif xa:
            xi1, xi2 = p['xi_1'], p['xi_2']
        tau = (times-t0) / p['tE']
        beta = u0
        if self.offsets is not None:
            # Prepared observation projections are immutable and time-specific.
            valid_times = jnp.all(times == self.times)
            north, east = self.offsets[:, 0], self.offsets[:, 1]
            tau = tau + jnp.where(valid_times, p['piEN']*north + p['piEE']*east, jnp.nan)
            beta = beta + p['piEN']*east - p['piEE']*north
        if xa:
            kwargs = dict(mode=m.xallarap, xi_1=xi1, xi_2=xi2, reference_time=m.t_ref)
            if m.xallarap in ('circular_elements', 'orbital_elements'):
                kwargs.update(period=p['period_xa'], inclination=p['inc_xa'], periapsis=p['peri_xa'], eccentricity=p.get('ecc_xa', 0.))
            else:
                kwargs.update(w1=p['w1'], w2=p['w2'], w3=p['w3'], line_of_sight_ratio=p.get('xa_szs', 0.), semimajor_axis_ratio=p.get('xa_ar', 1.))
            dtau, dbeta = _orbits.xallarap_offsets(times, **kwargs)
            if pair:
                # Xallarap offsets are linear in the projected primary position.
                tau2 = tau-dtau/p['source_mass_ratio']
                beta2 = beta-dbeta/p['source_mass_ratio']
            tau, beta = tau+dtau, beta+dbeta
        elif pair:
            tau2 = tau+(t0-p['t0_2'])/p['tE']
            beta2 = beta+(p['u0_2']-u0)
        valid = jnp.all(jnp.isfinite(jnp.stack(theta)))
        if 'period_xa' in p:
            valid = valid & (p['period_xa'] > 0)
        if 'ecc_xa' in p:
            valid = valid & (p['ecc_xa'] >= 0) & (p['ecc_xa'] < 1)
        if m.lens == 'single':
            valid = valid & (p['tE'] > 0)
            if pair:
                valid = valid & (p['flux_ratio'] >= 0) & (p.get('source_mass_ratio', 1.) > 0)
                tau = jnp.stack((tau, tau2))
                beta = jnp.stack((jnp.broadcast_to(beta, times.shape), jnp.broadcast_to(beta2, times.shape)))
                rho = jnp.stack((p.get('rho1', 0.), p.get('rho2', 0.)))[:, None]
            else:
                rho = p.get('rho', 0.)
            return jnp.where(valid, tau, jnp.nan), jnp.broadcast_to(beta, tau.shape), rho
        angle, separation = p['alpha'], p['s']
        if m.orbital_motion != 'static':
            orbit = evaluate_lens_orbit(times, p, m)
            angle, separation = orbit.angle, orbit.separation
        c, sn = jnp.cos(angle), jnp.sin(angle)
        return jnp.where(valid, beta*sn-tau*c, jnp.nan), jnp.where(valid, -beta*c-tau*sn, jnp.nan), p['rho'], p['q'], jnp.broadcast_to(separation, times.shape)

    def frame_metadata(self):
        import hashlib
        result = {"reference_observer": "earth", "t_ref": self.model.t_ref}
        if self.reference_observer is not None:
            table = self.reference_observer.table
            result.update(reference_observer="space",
                          ephemeris_sha256=hashlib.sha256(table.tobytes()).hexdigest())
        return result

    def metadata(self):
        return dict(owner='moasarc', parameters=list(self.names), parallax=self.model.parallax,
                    terrestrial=self.model.terrestrial, orbital_motion=self.model.orbital_motion,
                    xallarap=self.model.xallarap, **self.frame_metadata(),
                    ephemeris='bundled-Horizons/HJD-like' if self.model.parallax else None)
