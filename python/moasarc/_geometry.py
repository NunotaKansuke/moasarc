"""Prepared physical geometry, owned entirely by MOASARC.

Native boundary order is x,y,rho,q,s in the VBM centre-of-mass frame.
Observation-dependent parallax coefficients are prepared once in float64.
Repeated evaluation contains only JAX array arithmetic and orbital solves.
"""
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
from . import _orbits

BASE = ('t0', 'tE', 'u0', 'alpha', 's', 'q', 'rho')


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


class PreparedGeometry:
    def __init__(self, model, *, times=None, sky=None, site=None):
        if model.lens != 'binary' or model.source != 'single':
            raise NotImplementedError('geometry bridge currently requires binary lens and single source')
        self.model = model
        self.names = list(BASE)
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
            self.offsets = jnp.asarray(displacement)
            self.names += ['piEN', 'piEE']
        if model.orbital_motion != 'static':
            self.names += ['g1', 'g2', 'g3']
            if model.orbital_motion == 'kepler':
                self.names += ['lom_szs', 'lom_ar']
        if model.xallarap != 'none':
            self.names += ['xi_1', 'xi_2']
            if model.xallarap in ('circular_elements', 'orbital_elements'):
                self.names += ['period_xa', 'inc_xa', 'peri_xa']
                if model.xallarap == 'orbital_elements':
                    self.names += ['ecc_xa']
            else:
                self.names += ['w1', 'w2', 'w3']
                if model.xallarap == 'kepler_velocity':
                    self.names += ['xa_szs', 'xa_ar']
        self.names = tuple(self.names)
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
        tau = (times-p['t0']) / p['tE']
        beta = p['u0']
        if self.offsets is not None:
            # Prepared observation projections are immutable and time-specific.
            valid_times = jnp.all(times == self.times)
            north, east = self.offsets[:, 0], self.offsets[:, 1]
            tau = tau + jnp.where(valid_times, p['piEN']*north + p['piEE']*east, jnp.nan)
            beta = beta + p['piEN']*east - p['piEE']*north
        if m.xallarap != 'none':
            kwargs = dict(mode=m.xallarap, xi_1=p['xi_1'], xi_2=p['xi_2'], reference_time=m.t_ref)
            if m.xallarap in ('circular_elements', 'orbital_elements'):
                kwargs.update(period=p['period_xa'], inclination=p['inc_xa'], periapsis=p['peri_xa'], eccentricity=p.get('ecc_xa', 0.))
            else:
                kwargs.update(w1=p['w1'], w2=p['w2'], w3=p['w3'], line_of_sight_ratio=p.get('xa_szs', 0.), semimajor_axis_ratio=p.get('xa_ar', 1.))
            dtau, dbeta = _orbits.xallarap_offsets(times, **kwargs)
            tau, beta = tau+dtau, beta+dbeta
        angle, separation = p['alpha'], p['s']
        if m.orbital_motion != 'static':
            args = (times, p['s'], p['alpha'], p['g1'], p['g2'], p['g3'])
            if m.orbital_motion == 'circular':
                orbit = _orbits.circular_orbital_motion(*args, m.t_ref)
            else:
                orbit = _orbits.kepler_orbital_motion(*args, p['lom_szs'], p['lom_ar'], m.t_ref)
            angle, separation = orbit.angle, orbit.separation
        c, sn = jnp.cos(angle), jnp.sin(angle)
        valid = jnp.all(jnp.isfinite(jnp.stack(theta)))
        if 'period_xa' in p:
            valid = valid & (p['period_xa'] > 0)
        if 'ecc_xa' in p:
            valid = valid & (p['ecc_xa'] >= 0) & (p['ecc_xa'] < 1)
        return jnp.where(valid, beta*sn-tau*c, jnp.nan), jnp.where(valid, -beta*c-tau*sn, jnp.nan), p['rho'], p['q'], jnp.broadcast_to(separation, times.shape)

    def metadata(self):
        return dict(owner='moasarc', parameters=list(self.names), parallax=self.model.parallax,
                    terrestrial=self.model.terrestrial, orbital_motion=self.model.orbital_motion,
                    xallarap=self.model.xallarap, t_ref=self.model.t_ref,
                    ephemeris='bundled-Horizons/HJD-like' if self.model.parallax else None)
