"""Tests for the circular ``q``-chart orbit adapter and circular Galactic map."""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import moasarc


V_EARTH = (0.3, -0.8)


def _values():
    return dict(
        t0=9480.0, tE=30.0, u0=0.1, rho=0.01, q=3e-3, s=1.1, alpha=0.5,
        piEN=0.05, piEE=-0.03, theta_star=0.003,
        DS_raw=0.2, q1=2e-3, q2=-1e-3,
    )


def _adapters():
    orbit = moasarc.CircularQOrbitPhysicalAdapter(
        config=moasarc.CircularQOrbitAdapterConfig(lom_reference_epoch=9488.0)
    )
    galactic = moasarc.CircularGalacticPhysicalAdapter(
        v_earth=V_EARTH, orbit_adapter=orbit
    )
    return orbit, galactic


def test_circular_q_orbit_and_galactic_golden_values():
    orbit, galactic = _adapters()
    values = _values()
    g, logdet_orbit = orbit.decode_values(values)
    np.testing.assert_allclose(
        [float(g[k]) for k in ("g1", "g2", "g3")],
        [0.00159315, -0.00089738, 0.00258453], rtol=1e-5,
    )
    assert np.isfinite(float(logdet_orbit))
    values.update(g)
    physical, logdet = galactic.decode_values(values)
    np.testing.assert_allclose(
        [float(physical[k]) for k in ("ML", "DL", "DS", "mu_N", "mu_E")],
        [0.6318335671904685, 7.61658390514521, 8.787377157537152,
         3.137240767870429, -1.8931900312466692],
        rtol=1e-10,
    )
    np.testing.assert_allclose(float(logdet), 29.772465465411805, rtol=1e-10)


def test_circular_galactic_adapter_matches_gapmoe_param_type():
    pytest.importorskip("gapmoe.param_types")
    from gapmoe.param_types import ParamType

    pt = ParamType(lens="binary", source="single", orbital_motion="circular",
                   parallax=True, distance="sample")
    orbit, galactic = _adapters()
    values = _values()
    g, _ = orbit.decode_values(values)
    values.update(g)
    physical, logdet = galactic.decode_values(values)
    lc = jnp.array([values[k] for k in pt.names])
    ctx = {"thS": values["theta_star"], "vEarth": jnp.array(V_EARTH)}
    ref = pt.to_physical(lc, ctx)
    np.testing.assert_allclose(
        [float(physical[k]) for k in ("ML", "DL", "DS", "mu_N", "mu_E")],
        [float(x) for x in ref[:5]], rtol=1e-12,
    )
    np.testing.assert_allclose(
        float(logdet), float(pt.log_abs_det_jacobian(lc, ctx)), rtol=1e-12
    )


def test_circular_q_orbit_is_differentiable():
    orbit, _ = _adapters()
    v = _values()

    def f(x):
        w = dict(v, DS_raw=x[0], q1=x[1], q2=x[2])
        g, ld = orbit.decode_values(w)
        return ld + g["g1"] + g["g2"] + g["g3"]

    grad = jax.grad(f)(jnp.array([v["DS_raw"], v["q1"], v["q2"]]))
    assert np.all(np.isfinite(np.asarray(grad)))


def test_soft_ceiling_is_log_sigmoid():
    prior = moasarc.SoftCeiling(12.1, 0.3)
    got = float(prior.jax_log_prob(jnp.asarray(12.4)))
    np.testing.assert_allclose(got, float(jax.nn.log_sigmoid(-1.0)))
