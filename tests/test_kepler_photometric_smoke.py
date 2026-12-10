"""Synthetic photometric smoke tests for the higher-order batch route.

The real OB171630/KB230598 photometry is not present in this checkout.  These
tests exercise the same binary/finite-source/parallax/Kepler/nuisance path with
event-shaped times and explicitly do not stand in for a real-data fit.
"""

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
import pytest

import moasarc


EVENTS = (("OB171630", 8000.973), ("KB230598", 10063.8))


def _physical(t_ref):
    return {
        "t0": t_ref,
        "tE": 20.0,
        "u0": 0.1,
        "alpha": 0.3,
        "s": 1.2,
        "q": 0.1,
        "rho": 0.01,
        "piEN": 0.05,
        "piEE": -0.03,
        "g1": 0.001,
        "g2": 0.002,
        "g3": 0.003,
        "lom_szs": 0.02,
        "lom_ar": 1.05,
    }


def _event(name, t_ref, flux):
    times = np.linspace(t_ref - 2.0, t_ref + 2.0, 15)
    data = moasarc.LightCurveData(
        times,
        np.asarray(flux, dtype=float),
        np.full(times.shape, 0.05),
        name=name,
    )
    return moasarc.Event(sky=moasarc.SkyCoord(267.0, -34.0)).add(data)


def _kepler_model(name, t_ref, *, data, numerics=None):
    model = moasarc.BayesModel(
        data=data,
        engine="vbm",
        numerics=numerics or moasarc.Numerics(),
        microlensing=moasarc.MicrolensModel(
            parallax=True,
            orbital_motion="kepler",
            t_ref=t_ref,
        ),
    )
    model.photometry(reference=name)
    physical = _physical(t_ref)
    priors = {
        "t0": moasarc.Normal(t_ref, 2.0),
        "tE": moasarc.LogNormal(20.0, 0.5),
        "u0": moasarc.Normal(0.1, 0.3),
        "alpha": moasarc.Normal(0.3, 1.0),
        "s": moasarc.LogNormal(1.2, 0.3),
        "q": moasarc.LogNormal(0.1, 0.5),
        "rho": moasarc.LogUniform(1.0e-4, 0.1),
        "piEN": moasarc.Normal(0.05, 0.2),
        "piEE": moasarc.Normal(-0.03, 0.2),
        "g1": moasarc.Normal(0.001, 0.01),
        "g2": moasarc.Normal(0.002, 0.01),
        "g3": moasarc.Normal(0.003, 0.01),
        "lom_szs": moasarc.Normal(0.02, 0.2),
        "lom_ar": moasarc.Normal(1.05, 0.2),
        f"Fs_{name}": moasarc.LogNormal(2.0, 0.5),
        f"Fb_{name}": moasarc.Normal(0.3, 1.0),
    }
    for parameter, prior in priors.items():
        model.prior(parameter, prior)
    model.fixed(f"log_k_{name}", 0.0)
    model.likelihood("gaussian")
    return model, physical


@pytest.mark.vbm
@pytest.mark.parametrize("name,t_ref", EVENTS)
def test_kepler_parallax_prediction_and_native_diagnostic_are_finite(name, t_ref):
    physical = _physical(t_ref)
    seed = _kepler_model(
        name,
        t_ref,
        data=_event(name, t_ref, np.ones(15)),
    )[0]
    magnification = np.asarray(seed.predict(physical)[name].magnification)
    assert np.isfinite(magnification).all()

    model = _kepler_model(
        name,
        t_ref,
        data=_event(name, t_ref, 1.7 * magnification + 0.3),
    )[0]
    curve = model._microlensing_terms()[0].curve
    configuration = curve.configuration()
    assert configuration["execution"] == "batch"
    assert set(("piEN", "piEE", "g1", "g2", "g3", "lom_szs", "lom_ar")) <= set(
        configuration["geometry"]["parameters"]
    )
    direct = np.asarray(curve.magnification(curve.geometry.times, physical))
    native, diagnostics = curve.evaluate_with_diagnostics(curve.geometry.times, physical)
    np.testing.assert_allclose(direct, np.asarray(native), rtol=2.0e-12, atol=2.0e-12)
    assert np.isfinite(direct).all()
    assert np.all(np.asarray(diagnostics["status"]) == 0)


@pytest.mark.vbm
@pytest.mark.parametrize("name,t_ref", EVENTS)
def test_kepler_photometric_target_log_density_and_gradient(name, t_ref):
    physical = _physical(t_ref)
    seed = _kepler_model(
        name,
        t_ref,
        data=_event(name, t_ref, np.ones(15)),
    )[0]
    magnification = np.asarray(seed.predict(physical)[name].magnification)
    model = _kepler_model(
        name,
        t_ref,
        data=_event(name, t_ref, 1.7 * magnification + 0.3),
    )[0]
    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(
            parallax="direct", orbit="linear"
        ),
        jit=False,
    )
    check = target.check_gradients()
    assert np.isfinite(check.log_density)
    assert check.finite
    assert set(("piEN", "piEE", "g1", "g2", "g3", "lom_szs", "lom_ar")) <= set(
        target.physical_names
    )


def test_higher_order_legacy_route_is_rejected_explicitly():
    name, t_ref = EVENTS[0]
    with pytest.raises(ValueError, match=r"require Numerics\(execution='batch'"):
        model = _kepler_model(
            name,
            t_ref,
            data=_event(name, t_ref, np.ones(15)),
            numerics=moasarc.Numerics(execution="legacy"),
        )[0]
        model._microlensing_terms()


@pytest.mark.vbm
def test_kepler_cadence_rebuilds_parallax_at_node_epochs():
    name, t_ref = EVENTS[0]
    time = t_ref + np.linspace(-1, 1, 129)
    data = moasarc.LightCurveData(time, np.ones_like(time), .05*np.ones_like(time), name=name)
    event = moasarc.Event(sky=moasarc.SkyCoord(267., -34.)).add(data)
    model, physical = _kepler_model(name, t_ref, data=event)
    cadence = model.prepare_cadence(
        initial_values={**physical, f"Fs_{name}": 1.7, f"Fb_{name}": .3},
        parameterization=moasarc.ParameterizationConfig(parallax="direct", orbit="linear"),
    )
    z = cadence.full.initial_position
    assert len(cadence.bands[0].nodes) < len(time)
    full, full_grad = cadence.full.value_and_grad(z)
    approx, approx_grad = cadence.value_and_grad(z)
    # Pilot residual bound gives |delta log L| <= tol * sum |full residual|.
    a = np.asarray(model.predict(physical)[name].magnification)
    residual = (data.flux - (1.7*a + .3))/.05
    assert abs(float(full-approx)) <= 3e-6*np.abs(residual).sum() + 1e-8
    assert np.isfinite(approx_grad).all() and np.isfinite(full_grad).all()
