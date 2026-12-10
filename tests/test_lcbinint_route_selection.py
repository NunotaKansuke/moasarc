"""Focused regression tests for fixed lcbinint finite-source routing."""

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
    experiment = curve.configuration()["abi_version"] == "lcbinint-algebraic-batch-v2"
    if experiment:
        assert report.status == ("jit_only" if execution == "prepared" else "not_requested")
    elif execution == "prepared":
        assert report.status == "prepared"
        assert "point_source" in report.methods
        assert "hexadecapole" in report.methods
        assert curve._prepared_plan is not None
        # A fixed finite-source fallback is part of the plan; the old
        # algebraic critical-event callable is not used as a branch here.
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
    else:
        # Batch/auto uses lcbinint's native per-epoch dispatcher directly;
        # route calibration is intentionally not forced before the first
        # likelihood evaluation.
        assert report.status == "not_requested"
        assert curve._prepared_plan is None
        assert curve._ordinary_lcbinint_pipeline

    prediction, diagnostics = curve.evaluate_with_diagnostics(
        _data().time, PARAMETERS
    )
    assert np.isfinite(np.asarray(prediction)).all()
    if experiment:
        assert np.all(np.isin(np.asarray(diagnostics["status"]), [2, 3]))
        assert np.isnan(diagnostics["gradient_error"]).all()
    elif execution == "prepared":
        assert np.all(np.asarray(diagnostics["status"]) == 0)
    else:
        assert np.all(np.asarray(diagnostics["status"]) == 3)
        route = np.asarray(diagnostics["route_method"])
        assert 4 in route  # point source
        assert 0 in route  # hexadecapole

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


def test_uniform_batch_curve_uses_ordinary_pipeline_for_finite_values_and_gradients():
    times = np.asarray([8000.926023, 8000.938689])
    data = moasarc.LightCurveData(
        times,
        np.ones(times.size),
        np.ones(times.size),
        name="MOA_R",
    )
    values = {
        "t0": 8000.9727,
        "tE": 23.104,
        "u0": 0.0135,
        "alpha": -1.525934806410,
        "s": 1.854,
        "q": 0.0077885,
        "rho": 0.002802,
    }
    model = moasarc.BayesModel(
        data=data,
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(execution="batch", finite_source="finite"),
    )
    curve = model._microlensing_terms()[0].curve
    experiment = curve.configuration()["abi_version"] == "lcbinint-algebraic-batch-v2"
    assert curve.configuration()["value_route"] == ("algebraic-boundary" if experiment else "ordinary-routed-pipeline")

    magnification = np.asarray(curve.magnification(times, values))
    assert np.isfinite(magnification).all()

    diagnostic_value, diagnostics = curve.evaluate_with_diagnostics(times, values)
    np.testing.assert_array_equal(np.asarray(diagnostic_value), magnification)
    assert np.isfinite(np.asarray(diagnostic_value)).all()
    assert np.all(np.asarray(diagnostics["status"]) == (2 if experiment else 3))
    assert np.all(np.asarray(diagnostics["fallback_used"]) == (not experiment))

    value, gradient = jax.value_and_grad(
        lambda t0: jnp.sum(curve.magnification(times, {**values, "t0": t0}))
    )(values["t0"])
    assert np.isfinite(value)
    assert np.isfinite(gradient)


def test_uniform_ordinary_pipeline_chunks_long_dataset():
    # Keep this just above the moasarc chunk boundary.  The assertion is about
    # the public curve contract: chunking must not expose padding or turn a
    # finite ordinary integration into the algebraic NaN contract.
    times = np.linspace(7980.0, 8020.0, 257)
    data = moasarc.LightCurveData(
        times,
        np.ones(times.size),
        np.ones(times.size),
        name="MOA_R",
    )
    model = moasarc.BayesModel(
        data=data,
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(execution="batch", finite_source="finite"),
    )
    curve = model._microlensing_terms()[0].curve
    values = {**PARAMETERS}
    prediction = np.asarray(curve.magnification(times, values))
    assert prediction.shape == times.shape
    assert np.isfinite(prediction).all()
    _, diagnostics = curve.evaluate_with_diagnostics(times, values)
    assert np.all(np.asarray(diagnostics["status"]) == 3)


def test_fixed_route_matches_ordinary_lcbinint_linear_dispatcher():
    lcbinint = pytest.importorskip("lcbinint")
    times = _data().time
    from lcbinint_jax import cpp_backend
    options = dict(tol=1e-4, reltol=1e-4)
    if not hasattr(cpp_backend, "binary_algebraic_boundary_batch_value_jacobian_ffi"):
        # The experiment FFI uses radial integration. Match the reference
        # chart explicitly since its Python LightCurve defaults to angular.
        options.update(coordinates="vbm", finite_source_backend="algebraic_boundary",
                       binary_integration_chart="radial", finite_source_tol=1e-4,
                       finite_source_reltol=1e-4)
    reference_curve = lcbinint.LightCurve(
        options=lcbinint.Options(**options),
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
