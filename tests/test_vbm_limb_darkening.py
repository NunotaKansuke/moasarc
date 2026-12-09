"""MOASARC integration tests for autodiff-vbm linear limb darkening."""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import moasarc


jax.config.update("jax_enable_x64", True)

autodiff_vbm = pytest.importorskip("autodiff_vbm")
if not callable(getattr(autodiff_vbm, "binary_mag_limb_darkening_from_trajectory", None)):
    pytest.skip("LD-capable autodiff-vbm is not installed", allow_module_level=True)


PARAMETERS = {
    "t0": 0.0,
    "tE": 1.0,
    "u0": 0.2,
    "alpha": 0.3,
    "s": 1.2,
    "q": 0.1,
    "rho": 0.01,
}
TIMES = np.linspace(-0.12, 0.12, 7)
COEFFICIENT = 0.4


def _curve(*, numerics=None):
    return moasarc.Engine("vbm").curve(
        limb_darkening=moasarc.LimbDarkening.linear(COEFFICIENT),
        numerics=numerics or moasarc.Numerics(
            execution="batch", tol=1.0e-3, reltol=1.0e-3
        ),
    )


def test_explicit_vbm_selects_linear_ld_and_rejects_two_coefficient_ld():
    assert (
        moasarc.Engine("vbm").resolve(
            moasarc.LimbDarkening.linear(COEFFICIENT)
        )
        == "vbm"
    )
    with pytest.raises(ValueError, match="only linear limb darkening"):
        moasarc.Engine("vbm").resolve(
            moasarc.LimbDarkening.square_root(0.2, 0.1)
        )
    # Keep the default route stable and explicit: auto remains lcbinint for LD.
    assert (
        moasarc.Engine().resolve(moasarc.LimbDarkening.linear(COEFFICIENT))
        == "lcbinint"
    )


def test_moasarc_vbm_linear_ld_matches_direct_curve_and_has_jvp():
    curve = _curve(
        numerics=moasarc.Numerics(
            execution="batch",
            tol=1.0e-3,
            reltol=1.0e-3,
            strict=True,
        )
    )
    value = np.asarray(curve.magnification(TIMES, PARAMETERS))
    reference_curve = moasarc.Engine("vbm").curve(
        limb_darkening=moasarc.LimbDarkening.linear(COEFFICIENT),
        numerics=moasarc.Numerics(
            execution="batch",
            finite_source="finite",
            tol=1.0e-9,
            reltol=1.0e-9,
            strict=False,
        ),
    )
    expected = np.asarray(reference_curve.magnification(TIMES, PARAMETERS))
    budget = 1.0e-3 + 1.0e-3 * np.maximum(np.abs(expected), 1.0)
    np.testing.assert_array_less(np.abs(value - expected), budget)

    def objective(t0):
        return jnp.sum(
            curve.magnification(TIMES, {**PARAMETERS, "t0": t0})
        )

    total, gradient = jax.jit(jax.value_and_grad(objective))(0.001)
    assert np.isfinite(float(total))
    assert np.isfinite(float(gradient))

    # The carried derivative has no error estimate: near a caustic its error is
    # roughly 10^4 times the value tolerance, so compare it at a tight tolerance.
    tight_curve = _curve(
        numerics=moasarc.Numerics(
            execution="batch", finite_source="finite", tol=1.0e-7, reltol=1.0e-7
        )
    )

    def tight_objective(t0):
        return jnp.sum(
            tight_curve.magnification(TIMES, {**PARAMETERS, "t0": t0})
        )

    _, gradient = jax.jit(jax.value_and_grad(tight_objective))(0.001)

    # Compare the routed analytic JVP to an independently refined, forced
    # finite-contour JVP.  The old direct BinaryLightCurve reference used a
    # coarse fixed tolerance and is not a derivative certificate.
    def reference_objective(t0):
        return jnp.sum(
            reference_curve.magnification(
                TIMES, {**PARAMETERS, "t0": t0}
            )
        )

    reference_total, reference_gradient = jax.jit(
        jax.value_and_grad(reference_objective)
    )(0.001)
    np.testing.assert_allclose(float(total), float(reference_total), rtol=0.0, atol=7.0e-3)
    np.testing.assert_allclose(float(gradient), float(reference_gradient), rtol=0.0, atol=3.0e-2)

    # Do not finite-difference the coarse adaptive radial mesh here: a tiny
    # primal perturbation may legitimately select a different annulus set.
    # Fixed-mesh/plateau FD acceptance is covered in autodiff-vbm itself; this
    # integration test verifies that MOASARC preserves that analytic JVP.


def test_vbm_linear_ld_diagnostics_and_compiled_metadata_are_explicit():
    curve = _curve()
    prediction, diagnostics = curve.evaluate_with_diagnostics(TIMES, PARAMETERS)
    assert np.isfinite(np.asarray(prediction)).all()
    # VBM carries derivatives; there is no gradient-error estimate.
    assert set(np.asarray(diagnostics["status"])) == {0}
    assert diagnostics["metadata"]["value_route"] == "vbm-linear-limb-darkening-routed"
    assert diagnostics["metadata"]["abi_version"] == "m1-linear-limb-f64-v3"

    plan = moasarc.EvaluationPlan(
        fixed_limb_darkening=(COEFFICIENT, 0.0),
        finite_mask="all_true",
        value_atol=1.0e-3,
        value_rtol=1.0e-3,
        gradient_atol=3.0e-3,
    )
    compiled = moasarc.compile_m1_curve("vbm", PARAMETERS, TIMES, plan)
    assert np.isfinite(np.asarray(compiled.value())).all()
    assert compiled.metadata()["abi_version"] == "m1-linear-limb-f64-v3"
    assert compiled.lowered_native_call_counts("ordinary") == {
        "forward": 1,
        "jacobian": 0,
    }
    assert compiled.lowered_native_call_counts("jvp") == {
        "forward": 0,
        "jacobian": 1,
    }


def test_vbm_linear_ld_explicit_point_mask_uses_point_route():
    curve = _curve(
        numerics=moasarc.Numerics(execution="batch", finite_source="point")
    )
    prediction, diagnostics = curve.evaluate_with_diagnostics(TIMES, PARAMETERS)
    assert np.isfinite(np.asarray(prediction)).all()
    np.testing.assert_array_equal(np.asarray(diagnostics["method"]), 0)


def test_vbm_linear_ld_reselects_route_per_primal_and_keeps_jvp_local():
    times = np.linspace(-10.0, 10.0, 100)
    data = moasarc.LightCurveData(
        times,
        np.ones(times.size),
        np.ones(times.size),
        name="I",
        limb_darkening=moasarc.LimbDarkening.linear(COEFFICIENT),
    )
    model = moasarc.BayesModel(
        data=data,
        engine="vbm",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(
            execution="prepared",
            finite_source="adaptive",
            tol=1.0e-3,
            reltol=1.0e-3,
            grad_tol=3.0e-4,
            strict=False,
        ),
    )
    curve = model._microlensing_terms()[0].curve
    report = model.prepare(PARAMETERS)["I"]
    assert report.status == "jit_only"
    assert "adaptive" in report.reason
    prediction, diagnostics = curve.evaluate_with_diagnostics(times, PARAMETERS)
    assert np.isfinite(np.asarray(prediction)).all()
    method = np.asarray(diagnostics["method"])
    assert set(np.asarray(diagnostics["status"]).tolist()) == {0}
    assert set(method.tolist()) <= {0, 1, 2}
    assert {0, 1} <= set(method.tolist())
    assert diagnostics["route_method_codes"] == {
        "point_source": 0,
        "hexadecapole": 1,
        "finite_contour": 2,
    }
    # Preparation must not freeze this map for the whole chain.  Moving the
    # primal state changes the VBM BinaryMag2 decisions.
    _, shifted_diagnostics = curve.evaluate_with_diagnostics(
        times, {**PARAMETERS, "t0": 1.0}
    )
    shifted_method = np.asarray(shifted_diagnostics["method"])
    assert not np.array_equal(method, shifted_method)

    # The common fast paths must stay within the requested value budget of a
    # forced VBM contour calculation.  This independently checks both point
    # and LD-aware hexadecapole rows instead of only asserting route labels.
    finite_curve = moasarc.Engine("vbm").curve(
        limb_darkening=moasarc.LimbDarkening.linear(COEFFICIENT),
        numerics=moasarc.Numerics(
            execution="batch",
            finite_source="finite",
            tol=1.0e-3,
            reltol=1.0e-3,
        ),
    )
    finite_prediction = np.asarray(
        finite_curve.magnification(times, PARAMETERS)
    )
    budget = 1.0e-3 + 1.0e-3 * np.maximum(
        np.abs(finite_prediction), 1.0
    )
    np.testing.assert_array_less(
        np.abs(np.asarray(prediction) - finite_prediction), budget
    )

    # Check the selected hexadecapole derivative itself against a local
    # central difference.  The route may change at the next HMC state, but it
    # is fixed for this primal/JVP pair.
    hex_index = int(np.flatnonzero(method == 1)[0])
    hex_time = np.asarray([times[hex_index]])

    def hex_objective(t0):
        return curve.magnification(
            hex_time, {**PARAMETERS, "t0": t0}
        )[0]

    _, hex_gradient = jax.jit(jax.value_and_grad(hex_objective))(0.0)
    step = 1.0e-5
    hex_difference = (
        float(hex_objective(step)) - float(hex_objective(-step))
    ) / (2.0 * step)
    np.testing.assert_allclose(
        float(hex_gradient), hex_difference, rtol=2.0e-6, atol=2.0e-7
    )

    def objective(t0):
        return jnp.sum(curve.magnification(times, {**PARAMETERS, "t0": t0}))

    value, gradient = jax.jit(jax.value_and_grad(objective))(0.01)
    assert np.isfinite(float(value))
    assert np.isfinite(float(gradient))


def test_vbm_linear_ld_reaches_kepler_geometry_and_target():
    """The LD route must remain usable for the OB/KB higher-order model."""

    t_ref = 8000.973
    times = np.linspace(t_ref - 2.0, t_ref + 2.0, 15)
    data = moasarc.LightCurveData(
        times,
        np.ones(times.size),
        np.full(times.size, 0.05),
        name="OB",
        limb_darkening=moasarc.LimbDarkening.linear(COEFFICIENT),
    )
    model = moasarc.BayesModel(
        data=moasarc.Event(sky=moasarc.SkyCoord(267.0, -34.0)).add(data),
        engine="vbm",
        numerics=moasarc.Numerics(
            execution="batch", finite_source="adaptive", tol=1.0e-3, reltol=1.0e-3
        ),
        microlensing=moasarc.MicrolensModel(
            parallax=True, orbital_motion="kepler", t_ref=t_ref
        ),
    )
    model.photometry(reference="OB")
    physical = {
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
    curve = model._microlensing_terms()[0].curve
    assert curve.configuration()["value_route"] == "vbm-linear-limb-darkening-routed"
    prediction = np.asarray(curve.magnification(times, physical))
    assert np.isfinite(prediction).all()

    for name, prior in {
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
        "Fs_OB": moasarc.LogNormal(2.0, 0.5),
        "Fb_OB": moasarc.Normal(0.3, 1.0),
    }.items():
        model.prior(name, prior)
    model.fixed("log_k_OB", 0.0)
    model.likelihood("gaussian")
    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(
            parallax="direct", orbit="linear"
        ),
        jit=False,
    )
    check = target.check_gradients()
    assert check.finite
