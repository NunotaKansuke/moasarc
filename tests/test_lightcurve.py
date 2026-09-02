import numpy as np
import pytest

import jax
import jax.numpy as jnp

import moasarc


PARAMETERS = {
    "t0": 0.0, "tE": 1.0, "u0": 0.2, "alpha": 0.3,
    "s": 1.2, "q": 0.1, "rho": 0.01,
}


def test_engine_selection_is_simple_and_frozen_by_source_profile():
    assert moasarc.Engine().resolve() == "vbm"
    assert moasarc.Engine().resolve(moasarc.LimbDarkening.linear(0.4)) == "lcbinint"
    assert moasarc.Engine("lcbinint").resolve() == "lcbinint"
    assert moasarc.Engine("autodiff-vbm").name == "vbm"
    with pytest.raises(ValueError, match="uniform source"):
        moasarc.Engine("vbm").resolve(moasarc.LimbDarkening.linear(0.4))


def _real_magnification(engine, times, parameters, **kwargs):
    try:
        return moasarc.magnification(
            times, parameters, engine=engine,
            numerics=moasarc.Numerics(tol=1.0e-4, reltol=1.0e-4),
            **kwargs,
        )
    except ModuleNotFoundError as error:
        pytest.skip(str(error))


def test_real_engines_share_physical_convention_and_have_gradients():
    times = jnp.linspace(-0.12, 0.12, 5)
    vbm = _real_magnification("vbm", times, PARAMETERS)
    lcbinint = _real_magnification("lcbinint", times, PARAMETERS)
    np.testing.assert_allclose(vbm, lcbinint, rtol=3.0e-5, atol=8.0e-5)

    for engine in ("vbm", "lcbinint"):
        gradient = jax.grad(
            lambda t0: jnp.sum(
                _real_magnification(engine, times, {**PARAMETERS, "t0": t0})
            )
        )(PARAMETERS["t0"])
        assert jnp.isfinite(gradient)


def test_joint_gaussian_selects_engines_and_uses_base_flux_ratios():
    times = np.linspace(-0.12, 0.12, 4)
    uniform = moasarc.LightCurveData(
        times, np.ones(4), np.full(4, 0.03), name="I"
    )
    darkened = moasarc.LightCurveData(
        times, np.ones(4), np.full(4, 0.03), name="V",
        limb_darkening=moasarc.LimbDarkening.linear(0.4),
    )
    event = moasarc.Event("mixed").add(uniform).add(darkened)
    try:
        model = moasarc.Model(event=event, engine="auto")
        model.param("t0", moasarc.Normal(0.0, 0.1))
        for name, value in PARAMETERS.items():
            if name != "t0":
                model.fixed(name, value)
        component = model.likelihood("gaussian", base="I")
    except ModuleNotFoundError as error:
        pytest.skip(str(error))

    assert component.selected_engines == {"I": "vbm", "V": "lcbinint"}
    assert {"Fs_I", "Fb_I", "Fs_V", "Fb_V"}.issubset(model.param_names)
    target = model.compile()
    assert "z_log_Fs_I" in target.coordinate_names
    assert "z_log_ratio_Fs_V_to_Fs_I" in target.coordinate_names
    position = target.encode({"Fs_I": 2.0, "Fs_V": 3.0})
    decoded = target.decode(position)
    assert decoded["Fs_I"] == pytest.approx(2.0)
    assert decoded["Fs_V"] == pytest.approx(3.0)
    assert target.check_gradients().finite


def test_profile_likelihood_is_differentiable_without_flux_parameters():
    times = np.linspace(-0.12, 0.12, 5)
    magnification = np.asarray(_real_magnification("vbm", times, PARAMETERS))
    data = moasarc.LightCurveData(
        times, 1.7 * magnification + 0.2, np.full(times.size, 0.03), name="I"
    )
    model = moasarc.Model(data=data, engine="vbm")
    model.param("t0", moasarc.Normal(0.0, 0.1))
    for name, value in PARAMETERS.items():
        if name != "t0":
            model.fixed(name, value)
    component = model.likelihood("profile")
    assert component.required_flux_parameters == ()
    assert not any(name.startswith(("Fs_", "Fb_")) for name in model.param_names)
    assert model.compile().check_gradients().finite

    joint = moasarc.Model(
        data=data,
        engine="vbm",
        numerics=moasarc.Numerics(tol=1.0e-4, reltol=1.0e-4),
    )
    for name, value in PARAMETERS.items():
        joint.fixed(name, value)
    joint.likelihood("gaussian")
    target = joint.compile()
    initial = target.decode(target.initial_position)
    assert initial["Fs_I"] == pytest.approx(1.7, rel=1.0e-5)
    assert initial["Fb_I"] == pytest.approx(0.2, abs=1.0e-5)


def test_old_flux_switch_is_removed_and_future_likelihoods_are_explicit():
    times = np.linspace(-0.1, 0.1, 3)
    data = moasarc.LightCurveData(times, np.ones(3), np.ones(3), name="I")
    model = moasarc.Model(data=data)
    with pytest.raises(TypeError, match="flux= was removed"):
        model.likelihood("gaussian", flux="fit")
    with pytest.raises(NotImplementedError, match="student_t"):
        model.likelihood("student_t", nu=4.0)
    with pytest.raises(NotImplementedError, match="kernel='sho'"):
        model.likelihood("gp", kernel="sho")
