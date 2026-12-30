"""Single-lens photometry through the public model and prepared observer frame."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import moasarc as m
from moasarc.cadence import auto_cadence

lc = pytest.importorskip("lcbinint")
jax.config.update("jax_enable_x64", True)
T = np.linspace(9498., 9502., 41)
P = dict(t0=9500., u0=.04, tE=15., rho=.006)


def event(times=T, site=None):
    return m.Event(sky=m.SkyCoord(267., -34.)).add(m.LightCurveData(
        times, np.ones_like(times), .1*np.ones_like(times), name="I", site=site))


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("mode", ["none", "circular_elements", "orbital_elements",
                                  "circular_velocity", "kepler_velocity"])
def test_combined_trajectory_and_gradient(pair, mode):
    p = dict(P, piEN=.14, piEE=-.05)
    options = dict(lens="single", parallax=True, t_ref=9500.2, xallarap=mode)
    if pair:
        options.update(source="binary")
        p.update(rho1=p.pop("rho"), rho2=.008, flux_ratio=.32)
        if mode == "none":
            p.update(t0_2=9500.5, u0_2=-.06)
        else:
            p.update(source_mass_ratio=.7)
            if mode.endswith("velocity"):
                options.update(source_orbit_coordinates="xallarap")
    if mode != "none":
        p.update(xi_1=.025, xi_2=.012)
    if mode.endswith("elements"):
        p.update(period_xa=32., inc_xa=.4, peri_xa=.1)
    if mode == "orbital_elements":
        p.update(ecc_xa=.2)
    if mode.endswith("velocity"):
        p.update(w1=.004, w2=.011, w3=.006)
    if mode == "kepler_velocity":
        p.update(xa_szs=.2, xa_ar=1.4)
    curve = m.MicrolensModel(**options).curves(event())[0].curve
    # Keep MOASARC's fixed linear Horizons convention for both evaluations.
    # lcbinint's standalone annual parallax uses Hermite interpolation.
    ref = lc.LightCurve(**dict(options, parallax=False))
    bare = {k: v for k, v in p.items() if k not in ("piEN", "piEE")}
    north, east = np.asarray(curve.geometry.offsets).T
    def project(track, radius):
        x = track.x + p["piEN"]*north + p["piEE"]*east
        y = track.y + p["piEN"]*east - p["piEE"]*north
        return lc.single_lens_magnification(np.hypot(x, y), radius)
    if pair:
        tracks = ref.binary_source_components(T, bare)
        first = project(tracks.source1.trajectory, p["rho1"])
        second = project(tracks.source2.trajectory, p["rho2"])
        expected = (first+p["flux_ratio"]*second)/(1+p["flux_ratio"])
    else:
        expected = project(ref.source_trajectory(T, bare), p["rho"])
    names = curve.geometry.names
    assert set(names) == set(p)
    def predict(v):
        return curve.magnification(T, dict(zip(names, v)))
    v = jnp.asarray([p[k] for k in names])
    np.testing.assert_allclose(predict(v), expected, rtol=2e-7)
    direction = jnp.linspace(.01, .04, len(names))
    tangent = jax.jit(lambda v: jax.jvp(predict, (v,), (direction,))[1])(v)
    h = 1e-5
    fd = (predict(v+h*direction)-predict(v-h*direction))/(2*h)
    np.testing.assert_allclose(tangent, fd, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("pair", [False, True])
def test_cadence_and_contraction(pair):
    t = np.linspace(-1., 1., 2048)
    p = dict(t0=.01, tE=.8, u0=.02, rho=.003)
    if pair:
        p.update(t0_2=.2, u0_2=.05, rho1=p.pop("rho"), rho2=.01, flux_ratio=.4)
    lens = m.MicrolensModel(lens="single", source="binary" if pair else "single")
    data = event(t)
    data[0].flux[:] = 3*lens.predict(data, p)["I"].magnification+5+.01*np.sin(t)
    model = m.Model(m.System(lens), m.Photometry(data), priors={"t0": m.Normal(0., .1)},
                    fixed={k: v for k, v in p.items() if k != "t0"})
    target = model.compile({"t0": .01})
    z = target.initial_position
    proposal, report = auto_cadence(target, [z], None, 0)
    assert report["mode"] == "interpolated" and report["nodes"]["I"] < len(t)//2
    assert not proposal.bands[0].pointwise
    f, g = target.value_and_grad(z)
    fp, gp = proposal.value_and_grad(z)
    assert abs(fp-f) < .005
    np.testing.assert_allclose(gp, g, rtol=.005)


def test_point_and_alignment():
    model = m.MicrolensModel(lens="single")
    target = m.Model(m.System(model), m.Photometry(event()), priors={"u0": m.Normal(0., .1)},
                     fixed=dict(t0=9500., tE=15.), numerics=m.Numerics(finite_source="point"))
    assert target.check().ok
    fn = lambda u: model.predict(event(), dict(P, u0=u))["I"].magnification.sum()
    assert jax.grad(fn)(0.) == pytest.approx(0., abs=1.e-10)
    with pytest.raises(ValueError, match="lens orbit"):
        m.MicrolensModel(lens="single", orbital_motion="circular", t_ref=9500.)


def test_point_model_matches_analytic_pspl_and_gradient():
    lens = m.MicrolensModel(lens="single")
    point = m.Numerics(finite_source="point")
    controls = {"I": point}
    model = m.Model(m.System(lens), m.Photometry(event()), numerics=controls,
                    priors={"u0": m.Uniform(0., 1.)}, fixed=dict(t0=P["t0"], tE=P["tE"]))
    controls.clear()
    assert model.check({"u0": P["u0"]}).ok
    plan = lens.curves(event(), numerics=point)[0].curve.configuration()["plan"]
    assert plan["integrator_id"] == "lcbinint-single-f64"
    assert len(plan["native_sha256"]) == 64
    assert "rho" not in model.describe()["inputs"]["photometry"]
    def evaluate(u0):
        return m.magnification(T, dict(t0=P["t0"], tE=P["tE"], u0=u0),
                               microlensing=lens, numerics=point)
    u2 = ((T-P["t0"])/P["tE"])**2 + P["u0"]**2
    a, da = jax.jvp(evaluate, (P["u0"],), (1.,))
    np.testing.assert_allclose(a, (u2+2)/np.sqrt(u2*(u2+4)), rtol=1e-11)
    np.testing.assert_allclose(da, -8*P["u0"]/(u2*(u2+4))**1.5, rtol=1e-10)


def test_mixed_point_finite_model_needs_one_radius():
    data = event().add(m.LightCurveData(T, np.ones_like(T), np.ones_like(T), name="V"))
    system = m.System(m.MicrolensModel(lens="single"))
    point = m.Numerics(finite_source="point")
    config = {"I": point, "V": m.Numerics()}
    fixed = {k: P[k] for k in ("t0", "tE", "u0")}
    model = m.Model(system, m.Photometry(data), numerics=config, fixed=fixed)
    assert model.requirements() == {"rho": ("photometry",)}
    for bad in ({"I": point}, {"I": point, "V": None}):
        assert not m.Model(system, m.Photometry(data), numerics=bad, fixed=fixed).check().ok
    curves = system.lens.predict(data, P, numerics=config)
    assert np.all(curves["V"].magnification > curves["I"].magnification)
