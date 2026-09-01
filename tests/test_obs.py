import numpy as np
import pytest

import moasarc


def test_event_owns_light_curve_data_and_error_renormalization():
    site = moasarc.Site("ground", -43.99, 170.46)
    data = moasarc.LightCurveData(
        [1.0, 2.0],
        [100.0, 101.0],
        [2.0, 3.0],
        name="MOA",
        band="MOA-Red",
        observatory="Mt John",
        site=site,
        k=1.2,
        emin=0.5,
    )
    event = moasarc.Event(
        "MOA-test", sky=moasarc.SkyCoord("17:57:00", "-29:00:00")
    ).add(data)

    assert list(event) == [data]
    assert event[0].site is site
    np.testing.assert_allclose(
        data.effective_flux_err, 1.2 * np.sqrt(np.asarray([2.0, 3.0]) ** 2 + 0.5**2)
    )
    with pytest.raises(ValueError, match="duplicate dataset"):
        event.add(data)


def test_event_defaults_to_auto_engine_and_public_choices_are_built_in():
    event = moasarc.Event("auto-default").add(
        moasarc.LightCurveData([1.0, 2.0], [3.0, 3.0], [1.0, 1.0], name="x")
    )
    model = moasarc.Model(event=event)
    assert model.magnification_engine.mode == "auto"
    assert moasarc.available_engines()[:2] == ("auto", "lcbinint")
    assert not hasattr(moasarc, "register_engine")


def test_single_numerics_object_owns_common_and_lcbinint_controls():
    pytest.importorskip("lcbinint")
    numerics = moasarc.Numerics(
        tol=2.0e-5,
        reltol=3.0e-4,
        source_bins=80,
        caustic_bins=700,
        inverse_ray_grid="polar",
    )
    data = moasarc.LightCurveData([0.0], [1.0], [1.0])
    model = moasarc.Model(
        engine="lcbinint",
        event=moasarc.Event("numerics").add(data),
        numerics=numerics,
    )
    options = model.magnification_engine.for_dataset(data).options
    assert model.numerics is numerics
    assert options.tol == pytest.approx(2.0e-5)
    assert options.reltol == pytest.approx(3.0e-4)
    assert options.source_bins == 80
    assert options.caustic_bins == 700
    assert options.inverse_ray_grid == "polar"


def test_native_auto_engine_routes_each_epoch_and_uses_composed_likelihood():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    times = np.linspace(-0.3, 0.3, 101)
    data = moasarc.LightCurveData(
        times, np.linspace(100.0, 101.0, len(times)), np.ones(len(times)),
        name="hybrid",
    )
    event = moasarc.Event("hybrid").add(data)
    model = moasarc.Model(event=event)
    for name, value in {
        "t0": 0.0, "tE": 1.0, "u0": 0.01, "alpha": 0.5,
        "s": 0.95, "q": 0.01, "rho": 0.01,
    }.items():
        model.fixed(name, value)
    model.likelihood("gaussian", flux="fit")
    assert np.isfinite(model.log_prob_batch([[], []])).all()
    engine = model.magnification_engine
    curve = engine.for_dataset(data)
    curve.magnification(times, {
        "t0": 0.0, "tE": 1.0, "u0": 0.01, "alpha": 0.5,
        "s": 0.95, "q": 0.01, "rho": 0.01,
    })
    used = np.asarray(curve.diagnostics(len(times))["mask"])
    # The pilot's per-epoch recommendations are collapsed by the router's
    # majority vote into one stable dataset route.
    assert used.all()
    assert not hasattr(curve, "light_curve_log_likelihood_batch")
    diagnostics = engine.diagnostics()
    assert diagnostics["vbm_calls"] > 0
    assert diagnostics["vbm_failures"] == 0


def test_auto_engine_freezes_first_epoch_mask_and_locks_limb_darkening_to_lcbinint():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    times = np.linspace(-0.3, 0.3, 101)
    parameters = {
        "t0": 0.0,
        "tE": 1.0,
        "u0": 0.008,
        "alpha": 0.5,
        "s": 0.95,
        "q": 0.01,
        "rho": 0.01,
    }

    uniform = moasarc.LightCurveData(
        times, np.ones(len(times)), np.ones(len(times)), name="uniform"
    )
    uniform_model = moasarc.Model(
        event=moasarc.Event("sticky").add(uniform)
    )
    uniform_curve = uniform_model.magnification_engine.for_dataset(uniform)
    uniform_curve.magnification(times, parameters)
    first = np.asarray(uniform_curve.diagnostics(len(times))["mask"])
    shifted = dict(parameters, u0=0.012, alpha=0.55)
    uniform_curve.magnification(times, shifted)
    second = np.asarray(uniform_curve.diagnostics(len(times))["mask"])
    assert first.all()
    np.testing.assert_array_equal(second, first)

    darkened = moasarc.LightCurveData(
        times,
        np.ones(len(times)),
        np.ones(len(times)),
        name="darkened",
        limb_darkening=moasarc.LimbDarkening.linear(0.4),
    )
    darkened_model = moasarc.Model(
        event=moasarc.Event("darkened").add(darkened)
    )
    darkened_model.engine_diagnostics(reset=True)
    darkened_curve = darkened_model.magnification_engine.for_dataset(darkened)
    darkened_curve.magnification(times, parameters)
    assert not np.asarray(darkened_curve.diagnostics(len(times))["mask"]).any()
    assert darkened_model.engine_diagnostics()["vbm_calls"] == 0


def test_auto_route_cache_is_owned_by_each_dataset():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    first = moasarc.LightCurveData(
        np.linspace(-0.3, 0.3, 51), np.ones(51), np.ones(51), name="first"
    )
    second = moasarc.LightCurveData(
        np.linspace(-0.1, 0.1, 21), np.ones(21), np.ones(21), name="second"
    )
    model = moasarc.Model(event=moasarc.Event("two").add(first).add(second))
    engine = model.magnification_engine
    assert engine.for_dataset(first) is not engine.for_dataset(second)


def test_fixed_vbm_engine_matches_vbmicrolensing_light_curve():
    lcbinint = pytest.importorskip("lcbinint")
    vbm_module = pytest.importorskip("VBMicrolensing")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    times = np.asarray([-0.2, -0.05, 0.0, 0.05, 0.2])
    data = moasarc.LightCurveData(times, np.ones(5), np.ones(5), name="vbm")
    event = moasarc.Event("vbm").add(data)
    model = moasarc.Model(engine="vbm", event=event)
    params = {
        "t0": 0.0, "tE": 1.0, "u0": 0.01, "alpha": 0.5,
        "s": 0.95, "q": 0.01, "rho": 0.01,
    }
    actual = model.magnification_engine.for_dataset(data).magnification(times, params)
    solver = vbm_module.VBMicrolensing()
    solver.Tol = 1.0e-5
    expected = solver.BinaryLightCurve(
        [np.log(params["s"]), np.log(params["q"]), params["u0"],
         params["alpha"], np.log(params["rho"]), np.log(params["tE"]),
         params["t0"]],
        times.tolist(),
    )[0]
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    assert np.asarray(
        model.magnification_engine.for_dataset(data).diagnostics(len(times))["mask"]
    ).all()


def test_fixed_vbm_batch_uses_common_curve_level_integrator_path():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    times = np.linspace(-0.2, 0.2, 17)
    data = moasarc.LightCurveData(times, np.ones(len(times)), np.ones(len(times)))
    model = moasarc.Model(engine="vbm", event=moasarc.Event("vbm-batch").add(data))
    curve = model.magnification_engine.for_dataset(data)
    rows = [
        {"t0": 0.0, "tE": 1.0, "u0": 0.01, "alpha": 0.5,
         "s": 0.95, "q": 0.01, "rho": 0.01},
        {"t0": 0.01, "tE": 1.1, "u0": 0.02, "alpha": 0.4,
         "s": 1.05, "q": 0.02, "rho": 0.008},
    ]
    model.engine_diagnostics(reset=True)
    actual = curve.magnification_batch(times, rows)
    expected = np.asarray([curve.magnification(times, row) for row in rows])
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-12)
    # The VBM bridge receives one contiguous trajectory per parameter row;
    # diagnostics count evaluated epochs rather than Python/ABI calls.
    assert model.engine_diagnostics()["vbm_calls"] == 4 * len(times)


def test_fixed_vbm_batch_keeps_binary_source_in_the_common_layer():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    times = np.linspace(-0.15, 0.15, 13)
    data = moasarc.LightCurveData(times, np.ones(len(times)), np.ones(len(times)))
    model = moasarc.Model(
        engine="vbm",
        event=moasarc.Event("vbm-binary-source").add(data),
        physics=moasarc.Microlensing(source="binary"),
    )
    curve = model.magnification_engine.for_dataset(data)
    rows = [
        {"t0": 0.0, "tE": 1.0, "u0": 0.01, "alpha": 0.5,
         "s": 0.95, "q": 0.01, "rho": 0.01,
         "t0_2": 0.03, "u0_2": 0.02, "q_source": 0.4},
        {"t0": 0.01, "tE": 1.1, "u0": 0.02, "alpha": 0.4,
         "s": 1.05, "q": 0.02, "rho": 0.008,
         "t0_2": -0.01, "u0_2": 0.03, "q_source": 0.7},
    ]
    actual = curve.magnification_batch(times, rows)
    expected = np.asarray([curve.magnification(times, row) for row in rows])
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.parametrize("coefficients", [(0.4, 0.0), (0.3, 0.2)])
def test_fixed_vbm_preserves_limb_darkening_profile(coefficients):
    pytest.importorskip("lcbinint")
    vbm_module = pytest.importorskip("VBMicrolensing")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    c, d = coefficients
    times = np.linspace(-0.2, 0.2, 17)
    data = moasarc.LightCurveData(
        times,
        np.ones(len(times)),
        np.ones(len(times)),
        name="ld",
        limb_darkening=moasarc.LimbDarkening(c, d),
    )
    model = moasarc.Model(
        engine="vbm",
        event=moasarc.Event("ld").add(data),
        numerics=moasarc.Numerics(tol=1.0e-3),
    )
    parameters = {
        "t0": 0.0,
        "tE": 1.0,
        "u0": 0.01,
        "alpha": 0.5,
        "s": 0.95,
        "q": 0.01,
        "rho": 0.01,
    }
    curve = model.magnification_engine.for_dataset(data)
    actual = curve.magnification(data.time, parameters)
    solver = vbm_module.VBMicrolensing()
    solver.Tol = 1.0e-3
    solver.RelTol = 0.0
    solver.a1 = c
    solver.a2 = d
    solver.SetLDprofile(solver.LDlinear if d == 0.0 else solver.LDsquareroot)
    expected = solver.BinaryLightCurve(
        [np.log(parameters["s"]), np.log(parameters["q"]), parameters["u0"],
         parameters["alpha"], np.log(parameters["rho"]),
         np.log(parameters["tE"]), parameters["t0"]],
        times.tolist(),
    )[0]
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-12)
    assert np.asarray(curve.diagnostics(len(data.time))["mask"]).all()


def test_moasarc_lcbinint_backend_receives_high_order_modes_and_dataset_sites():
    pytest.importorskip("lcbinint")
    sky = moasarc.SkyCoord(269.25, -29.0)
    event = moasarc.Event("parallax", sky=sky)
    for name, longitude in (("A", 170.46), ("B", -70.40)):
        event.add(
            moasarc.LightCurveData(
                np.linspace(7999.5, 8000.5, 7),
                np.linspace(100.0, 102.0, 7),
                np.ones(7),
                name=name,
                site=moasarc.Site("ground", -30.0, longitude),
                limb_darkening=moasarc.LimbDarkening.linear(0.4),
            )
        )
    physics = moasarc.Microlensing(
        parallax=True,
        terrestrial=True,
        orbital_motion="circular",
        t_ref=8000.0,
    )
    model = moasarc.Model(engine="lcbinint", event=event, physics=physics)
    model.param("t0", moasarc.Uniform(7999.8, 8000.2))
    model.param("u0", moasarc.Uniform(0.05, 0.2))
    for name, value in {
        "tE": 20.0,
        "s": 1.2,
        "q": 0.05,
        "alpha": 0.3,
        "rho": 0.0,
        "piEN": 0.1,
        "piEE": -0.05,
        "g1": 0.0,
        "g2": 0.0,
        "g3": 0.0,
    }.items():
        model.fixed(name, value)
    model.likelihood("gaussian", flux="fit")
    assert np.isfinite(model.log_prob_batch([[8000.0, 0.1], [8000.05, 0.12]])).all()


def test_auto_engine_preserves_multisite_high_order_trajectory_on_lcbinint():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    event = moasarc.Event(
        "auto-high-order", sky=moasarc.SkyCoord(269.25, -29.0)
    )
    times = np.linspace(7999.7, 8000.3, 61)
    for name, longitude in (("A", 170.46), ("B", -70.40)):
        event.add(
            moasarc.LightCurveData(
                times,
                np.full(len(times), 100.0),
                np.ones(len(times)),
                name=name,
                site=moasarc.Site("ground", -30.0, longitude),
            )
        )
    physics = moasarc.Microlensing(
        parallax=True,
        terrestrial=True,
        orbital_motion="circular",
        t_ref=8000.0,
    )
    model = moasarc.Model(event=event, physics=physics)
    parameters = {
        "t0": 8000.0,
        "tE": 1.0,
        "u0": 0.01,
        "alpha": 0.5,
        "s": 0.95,
        "q": 0.01,
        "rho": 0.01,
        "piEN": 0.1,
        "piEE": -0.05,
        "g1": 0.0,
        "g2": 0.0,
        "g3": 0.0,
    }
    for name, value in parameters.items():
        model.fixed(name, value)
    model.likelihood("gaussian", flux="fit")
    engine = model.magnification_engine
    engine.diagnostics(reset=True)
    assert np.isfinite(model.log_prob_batch([[], []])).all()
    assert engine.diagnostics()["vbm_calls"] == 0
    for dataset in event:
        curve = engine.for_dataset(dataset)
        assert curve.parallax
        assert curve.orbital_motion == "circular"
        assert curve.site.kind == "ground"
