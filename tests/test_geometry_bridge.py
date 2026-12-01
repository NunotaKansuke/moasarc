"""Geometry ownership, native agreement, chain rule and preparation budgets."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import moasarc
from moasarc._geometry import PreparedGeometry

jax.config.update('jax_enable_x64', True)
P = dict(t0=9500., tE=10., u0=.2, alpha=.3, s=1.2, q=.1, rho=.01,
         piEN=.12, piEE=-.05, g1=.004, g2=.011, g3=.006,
         lom_szs=.2, lom_ar=1.4, xi_1=.01, xi_2=.02, period_xa=100.,
         inc_xa=.4, peri_xa=.3, ecc_xa=.2, w1=.004, w2=.011, w3=.006,
         xa_szs=.2, xa_ar=1.4)
T = np.array([9499.5, 9500.2, 9501.])


def event():
    return moasarc.Event(sky=moasarc.SkyCoord(267., -34.)).add(
        moasarc.LightCurveData(T, np.ones(3), np.ones(3), name='I',
                              site=moasarc.Site('ground', -29., -70.7)))


@pytest.mark.parametrize('mode', ['circular', 'kepler'])
def test_orbit_geometry_matches_independent_native_equations(mode):
    import lcbinint as lc
    m = moasarc.MicrolensModel(orbital_motion=mode, t_ref=9500.2)
    g = PreparedGeometry(m)
    x, y, rho, q, s = g.evaluate(jnp.asarray(T), *g.pack(P))
    native = lc.LightCurve(model=lc.Model(orbital_motion=mode, t_ref=9500.2),
                          options=lc.Options(coordinates='vbm')).finite_source_geometry(T, {k:v for k,v in P.items() if k in ('t0','tE','u0','alpha','s','q','rho','g1','g2','g3','lom_szs','lom_ar')})
    np.testing.assert_allclose(x, -np.asarray(native.source_x), atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(y, -np.asarray(native.source_y), atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(s, native.separation, atol=2e-12, rtol=2e-12)


def test_zero_circular_rates_have_finite_derivatives_and_static_limit():
    g = PreparedGeometry(moasarc.MicrolensModel(orbital_motion='circular', t_ref=9500.))
    p = dict(P, g1=0., g2=0., g3=0.)
    def f(rates):
        values = dict(p, **dict(zip(('g1','g2','g3'), rates)))
        return g.evaluate(jnp.asarray(T), *g.pack(values))[0]
    assert np.isfinite(jax.jacfwd(f)(jnp.zeros(3))).all()
    static = PreparedGeometry(moasarc.MicrolensModel())
    for a, b in zip(g.evaluate(jnp.asarray(T), *g.pack(p)), static.evaluate(jnp.asarray(T), *static.pack(p))):
        np.testing.assert_allclose(a, b, atol=1e-14)


@pytest.mark.parametrize('orbit,xa', [('static','none'), ('circular','circular_elements'),
    ('kepler','orbital_elements'), ('static','circular_velocity'), ('static','kepler_velocity')])
@pytest.mark.parametrize('engine', ['vbm', 'lcbinint'])
def test_all_geometry_parameters_connect_to_native_chain_rule(orbit, xa, engine):
    m = moasarc.MicrolensModel(parallax=True, terrestrial=True,
                              orbital_motion=orbit, xallarap=xa, t_ref=9500.2)
    # Finite differences of an adaptively re-meshed value carry the value
    # tolerance, so compare against AD at a tight VBM tolerance.
    numerics = moasarc.Numerics(tol=1e-9, reltol=1e-9) if engine == 'vbm' else None
    model = moasarc.BayesModel(event=event(), microlensing=m, engine=engine, numerics=numerics)
    curve = model._microlensing_terms()[0].curve
    names = curve.geometry.names
    theta = jnp.array([P[n] for n in names])
    f = jax.jit(lambda z: curve.magnification(T, dict(zip(names,z))).sum())
    value, gradient = jax.jit(jax.value_and_grad(f))(theta)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    for h in [2e-5, 1e-5]:
        # Physical central differences, both step sizes must agree with AD.
        fd = np.array([(float(f(theta+jnp.eye(len(names))[i]*h))-float(f(theta-jnp.eye(len(names))[i]*h)))/(2*h) for i in range(len(names))])
        np.testing.assert_allclose(gradient, fd, rtol=5e-4, atol=3e-4)


def test_parallax_preparation_never_calls_astronomy_in_repeated_evaluation(monkeypatch):
    import moasarc._geometry as geometry
    model = moasarc.BayesModel(event=event(), microlensing=moasarc.MicrolensModel(parallax=True, t_ref=9500.2))
    model.engine_diagnostics()
    def forbidden(*args, **kwargs):
        raise AssertionError('ephemeris must be prepared once')
    monkeypatch.setattr(geometry, '_annual_basis', forbidden)
    for pi in [.1, .2]:
        assert np.isfinite(model.predict(dict(P, piEN=pi))['I'].magnification).all()
    model.prior('piEN', moasarc.Normal(.1,.1))
    for name in model._microlensing_terms()[0].curve.geometry.names:
        if name != 'piEN': model.fixed(name,P[name])
    model.likelihood('profile')
    target = model.compile(initial_values={'piEN':.1})
    assert np.isfinite(target.value_and_grad(target.initial_position)[1]).all()


def test_high_order_missing_parameter_fails_before_sampling():
    model = moasarc.BayesModel(event=event(), microlensing=moasarc.MicrolensModel(orbital_motion='circular',t_ref=9500.))
    with pytest.raises(ValueError, match='g1'):
        model.predict({n:P[n] for n in ('t0','tE','u0','alpha','s','q','rho')})


@pytest.mark.parametrize('engine', ['vbm', 'lcbinint'])
def test_high_order_ad_uses_one_native_jacobian_and_no_forward(engine, native_counter):
    counts = native_counter(engine)
    model = moasarc.BayesModel(event=event(), engine=engine,
        microlensing=moasarc.MicrolensModel(parallax=True,orbital_motion='circular',t_ref=9500.2))
    f = jax.jit(jax.value_and_grad(lambda pi: model.predict(dict(P,piEN=pi))['I'].magnification.sum()))
    jax.block_until_ready(f(.1))
    before = counts()
    jax.block_until_ready(f(.11))
    assert counts() == {'forward': before['forward'], 'jacobian': before['jacobian'] + 1}


def test_prepared_sky_cannot_silently_change():
    model = moasarc.BayesModel(event=event(),microlensing=moasarc.MicrolensModel(parallax=True,t_ref=9500.))
    model.engine_diagnostics()
    model.event.sky.ra_deg += 1.
    with pytest.raises(RuntimeError, match='new BayesModel'):
        model.predict(P)


def test_prepared_observation_times_cannot_silently_change():
    model = moasarc.BayesModel(event=event(),microlensing=moasarc.MicrolensModel(parallax=True,t_ref=9500.))
    model.engine_diagnostics()
    model.event[0].time = model.event[0].time + 1.
    with pytest.raises(RuntimeError,match='new BayesModel'):
        model.predict(P)


def _check_linear_native_reference(site, times, actual, native):
    # MOASARC owns the trajectory and retains linear observer interpolation.
    # The experiment LightCurve switched its observer ephemeris to Hermite.
    from lcbinint_jax import cpp_backend

    fixture = json.loads((Path(__file__).parent / "data/linear_parallax_geometry.json").read_text())
    reference = fixture[site]
    np.testing.assert_array_equal(times, reference["t"])
    for row, name in enumerate(("source_x", "source_y")):
        np.testing.assert_allclose(actual[row], -np.asarray(reference[name]), atol=2e-12, rtol=2e-12)
        if hasattr(cpp_backend, "binary_algebraic_boundary_batch_value_jacobian_ffi"):
            np.testing.assert_allclose(actual[row], -np.asarray(getattr(native, name)), atol=2e-12, rtol=2e-12)


def test_prepared_parallax_matches_independent_native_geometry():
    import lcbinint as lc
    times = np.array([9470., 9500.2, 9530.])
    config = moasarc.MicrolensModel(parallax=True, terrestrial=True, t_ref=9500.2)
    geometry = PreparedGeometry(config, times=times, sky=event().sky, site=event()[0].site)
    actual = geometry.evaluate(jnp.asarray(times), *geometry.pack(P))
    native = lc.LightCurve(model=lc.Model(parallax=True, terrestrial=True,
        sky=lc.obs.SkyCoord(267., -34.), t_ref=9500.2),
        site=lc.obs.Site('ground', -29., -70.7),
        options=lc.Options(coordinates='vbm')).finite_source_geometry(times,
            {name:P[name] for name in geometry.names})
    _check_linear_native_reference("ground", times, actual, native)


def test_prepared_parallax_rejects_observation_time_derivatives():
    g = PreparedGeometry(moasarc.MicrolensModel(parallax=True,t_ref=9500.),
                         times=T, sky=event().sky)
    with pytest.raises(ValueError, match='observation-time derivatives'):
        jax.jacfwd(lambda t:g.evaluate(t,*g.pack(P))[0])(jnp.asarray(T))


def test_kepler_residual_and_implicit_derivative_near_high_eccentricity():
    from moasarc._orbits import _solve_kepler
    mean = jnp.concatenate([jnp.linspace(-np.pi,np.pi,1001),jnp.array([1e-8,1e-6,1e-4,.01,.1])])
    for eccentricity in [0., .9, .99, .999999]:
        anomaly, derivative = jax.jvp(lambda m:_solve_kepler(m,eccentricity), (mean,), (jnp.ones_like(mean),))
        np.testing.assert_allclose(anomaly-eccentricity*jnp.sin(anomaly), mean, atol=2e-14, rtol=0.)
        np.testing.assert_allclose(derivative*(1-eccentricity*jnp.cos(anomaly)), 1., atol=3e-15)
    m, e, h = .1, .999, 1e-6
    ad = jax.grad(lambda e:_solve_kepler(m,e))(e)
    fd = (_solve_kepler(m,e+h)-_solve_kepler(m,e-h))/(2*h)
    np.testing.assert_allclose(ad,fd,rtol=1e-7)


def test_geometry_scalar_contract_and_invalid_xallarap_domain():
    g = PreparedGeometry(moasarc.MicrolensModel(xallarap='orbital_elements',t_ref=9500.))
    with pytest.raises(ValueError,match='scalars'):
        g.pack(dict(P,xi_1=np.ones(2)))
    for bad in [dict(period_xa=0.),dict(period_xa=-1.),dict(ecc_xa=-.1),dict(ecc_xa=1.)]:
        assert np.isnan(g.evaluate(jnp.asarray(T),*g.pack(dict(P,**bad)))[0]).all()


def test_space_site_preparation_matches_native_and_validates_coverage():
    import lcbinint as lc
    table = np.array([[2459499.,0.,0.,.01], [2459500.,10.,5.,.02], [2459502.,30.,15.,.04]])
    config = moasarc.MicrolensModel(parallax=True, terrestrial=True, t_ref=9500.2)
    g = PreparedGeometry(config,times=T,sky=event().sky,site=moasarc.Site('space',table))
    actual = g.evaluate(jnp.asarray(T),*g.pack(P))
    native = lc.LightCurve(model=lc.Model(parallax=True,terrestrial=True,
        sky=lc.obs.SkyCoord(267.,-34.),t_ref=9500.2),site=lc.obs.Site('space',table),
        options=lc.Options(coordinates='vbm')).finite_source_geometry(T,{n:P[n] for n in g.names})
    _check_linear_native_reference("space", T, actual, native)
    with pytest.raises(ValueError,match='outside space ephemeris'):
        PreparedGeometry(config,times=T+100,sky=event().sky,site=moasarc.Site('space',table))


@pytest.mark.parametrize('mode',['circular_velocity','kepler_velocity'])
def test_zero_xallarap_amplitude_has_regular_cartesian_derivatives(mode):
    g = PreparedGeometry(moasarc.MicrolensModel(xallarap=mode,t_ref=9500.))
    def f(xi):
        return g.evaluate(jnp.asarray(T),*g.pack(dict(P,xi_1=xi[0],xi_2=xi[1])))[0]
    zero = jnp.zeros(2)
    ad = jax.jacfwd(f)(zero)
    assert np.isfinite(ad).all()
    h = 1e-6
    fd = jnp.stack([(f(zero+h*jnp.eye(2)[i])-f(zero-h*jnp.eye(2)[i]))/(2*h) for i in range(2)],axis=1)
    np.testing.assert_allclose(ad,fd,atol=1e-10,rtol=1e-8)
