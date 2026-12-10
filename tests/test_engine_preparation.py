"""Explicit engine preparation and geometry-owned planned execution."""

import jax
import numpy as np
import pytest

import moasarc


jax.config.update("jax_enable_x64", True)

P = dict(t0=0.0, tE=1.0, u0=0.2, alpha=0.3, s=1.2, q=0.1, rho=0.01)


def data():
    return moasarc.LightCurveData(
        np.array([-0.02, 0.02]),
        np.ones(2),
        np.ones(2),
        name="I",
    )


def test_lcbinint_point_preparation_installs_one_fixed_plan_and_jvp():
    model = moasarc.BayesModel(
        data=data(),
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(
            execution="prepared", finite_source="point"
        ),
    )
    curve = model._microlensing_terms()[0].curve
    report = model.prepare(P)["I"]
    assert report.status == "prepared"
    assert report.plan_id
    assert report.methods == ("point_source", "point_source")
    assert report.groups == 1
    assert report.calls == 1

    value, gradient = jax.jit(
        jax.value_and_grad(
            lambda t0: curve.magnification(
                data().time, {**P, "t0": t0}
            ).sum()
        )
    )(0.001)
    assert np.isfinite(value)
    assert np.isfinite(gradient)
    assert curve.preparation_report.plan_id == report.plan_id

    reused = curve.prepare(P, times=data().time)
    assert reused.reused
    assert reused.plan_id == report.plan_id
    assert reused.calls == 2


def test_prepared_valid_route_does_not_eagerly_run_algebraic_fallback(native_counter):
    """A certified plan must not pay for both branches of a JAX where."""

    model = moasarc.BayesModel(
        data=data(),
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(
            execution="prepared", finite_source="point"
        ),
    )
    curve = model._microlensing_terms()[0].curve
    model.prepare(P)

    counters = native_counter("lcbinint")
    result = curve.magnification(data().time, P)
    result.block_until_ready()
    assert np.isfinite(np.asarray(result)).all()
    assert counters() == {
        "forward": 0,
        "jacobian": 0,
    }


def test_prepared_model_compile_uses_the_same_curve_plan():
    numerics = moasarc.Numerics(execution="prepared", finite_source="point")
    model = moasarc.BayesModel(
        data=data(), engine="lcbinint", microlensing=moasarc.MicrolensModel(),
        numerics=numerics,
    )
    for name in ("t0", "tE", "u0", "alpha", "s", "q", "rho"):
        model.prior(name, moasarc.Normal(P[name], 1.0))
    model.likelihood("profile")
    target = model.compile(initial_values=P)
    metadata = target.metadata()
    assert metadata["engine_preparation"]["I"]["status"] == "prepared"
    assert metadata["engine_preparation"]["I"]["plan_id"]


def test_orbit_with_changing_separation_uses_native_trajectory_route():
    model = moasarc.BayesModel(
        data=data(),
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(
            orbital_motion="circular", t_ref=0.0
        ),
        numerics=moasarc.Numerics(execution="prepared"),
    )
    values = {**P, "g1": 0.02, "g2": 0.01, "g3": 0.01}
    report = model.prepare(values)["I"]
    if model.engine_diagnostics()["datasets"]["I"]["abi_version"] == "lcbinint-algebraic-batch-v2":
        assert report.status == "jit_only"
    else:
        assert report.status == "prepared"
        assert report.methods == ("trajectory_dispatch", "trajectory_dispatch")
    assert np.isfinite(model.predict(values)["I"].magnification).all()


def test_orbit_point_route_keeps_point_source_plan_and_geometry_jvp():
    model = moasarc.BayesModel(
        data=data(),
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(
            orbital_motion="circular", t_ref=0.0
        ),
        numerics=moasarc.Numerics(
            execution="prepared", finite_source="point"
        ),
    )
    curve = model._microlensing_terms()[0].curve
    values = {**P, "g1": 0.02, "g2": 0.01, "g3": 0.01}
    report = model.prepare(values)["I"]
    if curve.configuration()["abi_version"] == "lcbinint-algebraic-batch-v2":
        assert report.status == "jit_only"
    else:
        assert report.status == "prepared"
        assert report.methods == ("point_source", "point_source")
    value, gradient = jax.jit(
        jax.value_and_grad(
            lambda t0: curve.magnification(
                data().time, {**values, "t0": t0}
            ).sum()
        )
    )(0.001)
    assert np.isfinite(value)
    assert np.isfinite(gradient)


@pytest.mark.vbm
def test_vbm_preparation_is_explicit_jit_only_not_fake_route_calibration():
    model = moasarc.BayesModel(
        data=data(),
        engine="vbm",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(execution="warmup"),
    )
    report = model.prepare(P)["I"]
    assert report.status == "jit_only"
    assert report.plan_id is None


def test_preparation_drift_warning_is_opt_in():
    model = moasarc.BayesModel(
        data=data(),
        engine="lcbinint",
        microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(
            execution="prepared",
            finite_source="point",
            warn_on_preparation_drift=True,
        ),
    )
    curve = model._microlensing_terms()[0].curve
    model.prepare(P)
    with pytest.warns(RuntimeWarning, match="prepared engine route"):
        curve.magnification(data().time, {**P, "s": 1.21})
