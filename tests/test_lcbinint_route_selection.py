"""Focused regression tests for fixed LCBININT finite-source routing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import moasarc


jax.config.update("jax_enable_x64", True)


PARAMETERS = {
    "t0": 8000.9725,
    "tE": 22.799,
    "u0": 0.0137,
    "alpha": -1.613002906410,
    "s": 0.527,
    "q": 0.0078074,
    "rho": 0.001302,
}


def _data():
    # The window contains both the smooth, far-from-caustic wings and the
    # finite-source peak.  It is deliberately event-independent synthetic
    # geometry, not a copied event-side data file.
    times = np.linspace(7980.0, 8020.0, 41)
    return moasarc.LightCurveData(
        times,
        np.ones(times.size),
        np.ones(times.size),
        name="MOA_R",
        limb_darkening=moasarc.LimbDarkening.linear(0.55845),
    )


@pytest.mark.parametrize("execution", ("batch", "prepared"))
def test_linear_limb_darkening_uses_finite_source_routes(execution):
    model = moasarc.BayesModel(
        data=_data(),
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(execution=execution),
    )
    curve = model._microlensing_terms()[0].curve
    report = model.prepare(PARAMETERS)["MOA_R"]
    assert report.status == "prepared"
    assert "point_source" in report.methods
    assert "hexadecapole" in report.methods
    assert curve._prepared_plan is not None
    # A fixed finite-source fallback is part of the plan; the old algebraic
    # critical-event callable is not used as a branch here.
    assert curve._prepared_plan.fallback_function is not None
    geometry = curve.geometry.evaluate(
        jnp.asarray(_data().time), *curve.geometry.pack(PARAMETERS)
    )
    fallback = curve._prepared_plan.fallback_function(
        geometry[0],
        geometry[1],
        geometry[4][0],
        geometry[3],
        geometry[2],
        0.55845,
        0.0,
    )
    assert np.isfinite(np.asarray(fallback.magnification)).all()

    prediction, diagnostics = curve.evaluate_with_diagnostics(
        _data().time, PARAMETERS
    )
    assert np.isfinite(np.asarray(prediction)).all()
    assert np.all(np.asarray(diagnostics["status"]) == 0)

    value, gradient = jax.jit(
        jax.value_and_grad(
            lambda t0: jnp.sum(
                curve.magnification(
                    _data().time, {**PARAMETERS, "t0": t0}
                )
            )
        )
    )(PARAMETERS["t0"])
    assert np.isfinite(value)
    assert np.isfinite(gradient)


def test_direct_moasarc_api_keeps_signature_and_is_finite():
    values = moasarc.magnification(
        _data().time,
        PARAMETERS,
        engine="lcbinint",
        limb_darkening=moasarc.LimbDarkening.linear(0.55845),
    )
    assert np.isfinite(np.asarray(values)).all()
    gradient = jax.grad(
        lambda t0: jnp.sum(
            moasarc.magnification(
                _data().time,
                {**PARAMETERS, "t0": t0},
                engine="lcbinint",
                limb_darkening=moasarc.LimbDarkening.linear(0.55845),
            )
        )
    )(PARAMETERS["t0"])
    assert np.isfinite(gradient)


def test_fixed_route_matches_ordinary_lcbinint_linear_dispatcher():
    lcbinint = pytest.importorskip("lcbinint")
    times = _data().time
    reference_curve = lcbinint.LightCurve(
        options=lcbinint.Options(tol=1.0e-4, reltol=1.0e-4),
        limb_darkening=lcbinint.LimbDarkening.linear(0.55845),
    )
    reference = np.asarray(reference_curve(times, PARAMETERS))

    model = moasarc.BayesModel(
        data=_data(),
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(execution="prepared"),
    )
    curve = model._microlensing_terms()[0].curve
    model.prepare(PARAMETERS)
    actual = np.asarray(curve.magnification(times, PARAMETERS))
    assert np.isfinite(reference).all()
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, reference, rtol=2.0e-6, atol=2.0e-6)
