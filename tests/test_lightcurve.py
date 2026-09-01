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


def test_mixed_event_selects_per_dataset_and_compiles_sampled_fluxes():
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
        component = model.likelihood("gaussian", flux="sample")
    except ModuleNotFoundError as error:
        pytest.skip(str(error))

    assert component.selected_engines == {"I": "vbm", "V": "lcbinint"}
    with pytest.raises(ValueError, match="flux_all"):
        model.compile()

    model.param("flux_all", moasarc.Normal(1.0, 0.5))
    assert model.compile().check_gradients().finite


@pytest.mark.parametrize("flux", ("fit", "marginalize"))
def test_profiled_flux_modes_are_differentiable(flux):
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
    model.likelihood("gaussian", flux=flux)
    assert model.compile().check_gradients().finite
