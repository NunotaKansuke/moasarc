"""Contract tests for the declarative API and its existing inference backend."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import moasarc as m
import numpy as np
import pytest
from moasarc.cadence import _Band

jax.config.update("jax_enable_x64", True)

FIXED = {"tE": 1.0, "u0": 0.3, "alpha": 0.2, "s": 1.2, "q": 0.001, "rho": 0.001}


def event(epoch=0.0):
    t = np.linspace(-1.0, 1.0, 30)
    result = m.Event("synthetic", sky=m.SkyCoord(270.0, -28.0))
    for name, scale in (("I", 1.0), ("V", 0.7)):
        result.add(m.LightCurveData(t + epoch, 1.0 + scale * np.cos(t), 0.05 + 0.01 * t, name=name))
    return result


def test_structural_check_and_ownership():
    phot = m.Photometry(event())
    partial = m.Model(m.System(), phot, fixed=FIXED)
    assert partial.requirements() == {"t0": ("photometry",)}
    assert "Missing t0" in partial.summary()
    assert not partial.check().ok
    assert partial.check({"t0": 0.0}).missing == partial.requirements()
    with pytest.raises(ValueError, match="Missing t0"):
        m.Model(m.System(), phot, fixed=FIXED).nuts()
    with pytest.raises(ValueError, match="Missing t0"):
        partial.compile()
    prior = {"t0": m.Normal(0.0, 0.3)}
    bad = m.Model(
        m.System(),
        phot,
        m.Observation("extra", ("t0",), lambda x: x, data_ids=("I",)),
        priors=prior,
        fixed={**FIXED, "t0": 0.0, "typo": 0.0},
    )
    text = str(bad.check())
    assert "Conflicting definitions" in text and "Data I" in text and "Unused" in text
    loop = (m.Derived("a", ("b",), jnp.exp), m.Derived("b", ("a",), jnp.log))
    assert "Cyclic" in str(m.Model(m.System(derived=loop), phot, priors=prior).check())


def _central_gradient(target, step):
    """Reference derivative at a smooth test point in sampler coordinates."""
    x = target.initial_position
    return np.asarray(
        [
            (target.log_density(x + d) - target.log_density(x - d)) / (2 * step)
            for d in step * np.eye(x.size)
        ]
    )


def test_custom_quantities_with_dependencies():
    obs = m.Observation("independent", ("c",), lambda c: -0.5 * (c - 1) ** 2)
    system = m.System(
        derived=(m.Derived("c", ("b",), lambda b: b + 1), m.Derived("b", ("a",), lambda a: 2 * a))
    )
    spec = m.Model(system, obs, priors={"a": m.Normal(0.0, 1.0)})
    report = spec.check({"a": 0.3})
    assert report.ok and np.isfinite(report.log_density)
    target = spec.compile({"a": 0.3})
    gradient = target.check_gradients().gradient
    np.testing.assert_allclose(gradient, [-1.5])
    np.testing.assert_allclose(gradient, _central_gradient(target, step=1e-5), rtol=1e-8)
    np.testing.assert_allclose(target.decode_samples(np.array([[0.3], [0.6]]))["c"], [1.6, 2.2])


def test_finite_difference_detects_a_finite_but_incorrect_gradient():
    broken = m.Model(
        m.System(), m.Observation("bad", ("a",), jax.lax.stop_gradient), priors={"a": m.Normal(0.0, 1.0)}
    )
    point = {"a": 0.3}
    assert broken.check(point).ok
    target = broken.compile(point)
    error = _central_gradient(target, step=1e-5) - target.check_gradients().gradient
    np.testing.assert_allclose(error, [1.0], rtol=1e-8)


def test_check_distinguishes_invalid_density_and_nonfinite_gradient():
    model = m.Model(
        m.System(),
        m.Constraint("nonnegative", ("a",), lambda a: a >= 0),
        m.Observation("root", ("a",), lambda a: -jnp.sqrt(a)),
        priors={"a": m.Normal(0.0, 1.0)},
    )
    assert model.check().ok
    with pytest.raises(ValueError, match="Non-finite log density"):
        model.check({"a": -1.0}).require()
    at_boundary = model.check({"a": 0.0})
    assert not at_boundary.ok and np.isfinite(at_boundary.log_density)
    assert "Non-finite gradient at start for z_a" in str(at_boundary)
    assert model.check({"a": 1.0}).ok


@pytest.mark.parametrize("parallax", [False, True])
def test_same_density_gradient_and_chart_as_explicit_backend(parallax):
    data = event(9000.0)
    lens = m.MicrolensModel(parallax=parallax, t_ref=9000.0 if parallax else None)
    priors = {"t0": m.Uniform(8999.0, 9001.0)}
    legacy = m.BayesModel(event=data, microlensing=lens)
    legacy.prior("t0", priors["t0"])
    for name, value in FIXED.items():
        legacy.fixed(name, value)
    start = {"t0": 9000.05}
    if parallax:
        priors["piE"] = m.Isotropic(m.Uniform(0.0, 2.0))
        legacy.uniform_parallax_amplitude(0.0, 2.0)
        start.update(piEN=-0.13, piEE=0.04)
    legacy.likelihood("profile")
    model = m.Model(m.System(lens), m.Photometry(data), priors=priors, fixed=FIXED)
    a, b = legacy.compile(initial_values=start), model.compile(start)
    assert a.coordinate_names == b.coordinate_names
    np.testing.assert_allclose(a.initial_position, b.initial_position)
    for offset in (0.0, 0.035):
        x = b.initial_position + offset
        ref, got = a.check_gradients(x), b.check_gradients(x)
        assert got.finite
        np.testing.assert_allclose(ref.log_density, got.log_density, rtol=1e-12)
        np.testing.assert_allclose(ref.gradient, got.gradient, rtol=1e-12)


def test_selective_flux_and_grid_use_the_observed_blend():
    data = event()
    phot = m.Photometry(data, source={"I": m.LogNormal(0.5, 0.3)})
    system = m.System(derived=(m.Derived("t0", ("Fs_I",), lambda f: f / 10),))
    obs = m.Observation("independent", ("Fs_I",), lambda f: -0.5 * f**2)
    model = m.Model(system, obs, phot, fixed=FIXED)
    data.add(m.LightCurveData([1.0], [1.0], [1.0], name="later"))
    start = {"Fs_I": 0.5}
    assert model.check(start).ok, model.check(start)
    target = model.compile(start)
    assert target.physical_names == ("Fs_I",)
    obs_pred = model.predict(start)
    assert set(obs_pred) == {"I", "V"}
    assert obs_pred["I"].source_flux == 0.5
    expected = np.average(data[0].flux - 0.5 * obs_pred["I"].magnification, weights=data[0].weight)
    np.testing.assert_allclose(obs_pred["I"].blend_flux, expected)
    grid = model.predict(start, times=np.linspace(-1, 1, 137))
    for name in ("I", "V"):
        np.testing.assert_allclose(obs_pred[name].source_flux, grid[name].source_flux)
        np.testing.assert_allclose(obs_pred[name].blend_flux, grid[name].blend_flux)
        assert grid[name].flux.shape == (137,)


def test_compressed_interpolation_with_shared_source():
    times = np.linspace(0.0, 0.5, 130)
    data = m.LightCurveData(times, np.sin(times), 0.1 + 0.1 * times)
    curve = SimpleNamespace(magnification=lambda t, p: 1.0 + p["Fs_data"] * t**2)
    term = SimpleNamespace(data=data, curve=curve)
    lc = m.LightCurveLikelihood([data], curves=[term], likelihood="profile", shared_source=("data",))
    point = {"Fs_data": 0.4}
    band = _Band(term, lc, [point], 3e-6)
    assert len(band.nodes) < len(times) // 2
    approx = lambda p: band.log_density(curve, data.time[band.nodes], p)
    got, grad = jax.value_and_grad(approx)(point)
    expected, full_grad = jax.value_and_grad(lc.log_density)(point)
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    np.testing.assert_allclose(grad["Fs_data"], full_grad["Fs_data"], rtol=1e-11)


def test_render_missing_and_resolved_models(tmp_path):
    import shutil
    import xml.etree.ElementTree as ET

    missing = m.Model(m.System(), m.Photometry(event()), fixed=FIXED)
    graph = m.render_model(missing, tmp_path / "plan.dot")
    assert graph.source == (tmp_path / "plan.dot").read_text()
    assert "t0 (missing)" in graph.source
    model = m.Model(m.System(), m.Photometry(event()), fixed=FIXED, priors={"t0": m.Normal(0.0, 1.0)})
    assert model.describe()["photometry"]["datasets"]["V"]["epochs"] == 30
    if shutil.which("dot"):
        m.render_model(model, tmp_path / "model.svg")
        root = ET.parse(tmp_path / "model.svg").getroot()
        assert "photometry (profile)" in "".join(root.itertext())


@pytest.mark.parametrize("mode", ["joint_cmd", "conditional"])
def test_galactic_measure_shared_with_legacy_backend(mode):
    class Provider:
        names = ("theta_star", "Fs_I", "Fs_V")

        def metadata(self):
            bands = {
                k: {
                    "flux_name": f"Fs_{k}",
                    "zero_point": 25.0,
                    "flux_unit": 1.0,
                    "extinction_convention": "apparent",
                }
                for k in ("V", "I")
            }
            return {
                "mode": mode,
                "include_event_rate": True,
                "sampled_distance": True,
                "murel_interpolation": "bilinear",
                "theta_star_owned": True,
                "theta_star_measure": "log",
                "units": {"theta_star": "mas", "Fs_I": "flux", "Fs_V": "flux"},
                "calibration": {"bands": bands, "reference_band": "I", "color_bands": ("V", "I")},
            }

        def log_density(self, values):
            return -0.5 * jnp.log(values["theta_star"] / 0.003) ** 2

    class Galaxy:
        def moasarc_prior(self, **kwargs):
            assert kwargs["mode"] == mode and kwargs["theta_star_owned"]
            assert kwargs["calibrations"] == {"test": True}
            return Provider()

    source = m.LogNormal(1.0, 0.5) if mode == "conditional" else None
    data = event()
    blend = m.Normal(0.0, 1.0)
    phot = m.Photometry(data, flux="joint", reference="I", blend=blend, source=source)
    galaxy = m.Galactic(Galaxy(), mode=mode, calibrations={"test": True})
    fixed = dict(**FIXED, t0=0.0)
    spec = m.Model(m.System(), galaxy, phot, fixed=fixed)
    assert spec.check().ok, spec.check()
    assert spec.describe()["owners"]["theta_star"] == "galactic"
    assert f"Galactic prior  {mode}" in spec.summary()
    if mode == "joint_cmd":
        assert spec.describe()["sampled"][:3] == ["theta_star", "Fs_V", "Fs_I"]
    legacy = m.BayesModel(event=data, microlensing=m.MicrolensModel())
    legacy.photometry(reference="I")
    legacy.galactic_prior(Provider(), source_from_provider=True)
    if source:
        for d in data:
            legacy.prior("Fs_" + d.name, source)
    for d in data:
        legacy.prior("Fb_" + d.name, blend)
        legacy.fixed("log_k_" + d.name, 0.0)
    for name, value in fixed.items():
        legacy.fixed(name, value)
    legacy.likelihood("gaussian")
    start = {"theta_star": 0.004, "Fs_I": 1.0, "Fs_V": 0.7, "Fb_I": 0.1, "Fb_V": 0.1}
    a, b = legacy.compile(initial_values=start), spec.compile(start)
    assert a.coordinate_names == b.coordinate_names
    expected, got = a.check_gradients(), b.check_gradients()
    assert got.finite
    np.testing.assert_allclose(expected.log_density, got.log_density)
    np.testing.assert_allclose(expected.gradient, got.gradient)
    conflict = m.Model(m.System(), phot, galaxy, priors={"theta_star": m.LogFlat()}, fixed=fixed)
    assert "Conflicting definitions" in str(conflict.check())
    if not source:
        duplicate = m.Model(m.System(), phot, galaxy, priors={"Fs_I": m.LogFlat()}, fixed=fixed)
        assert "Conflicting definitions" in str(duplicate.check())


def test_project_persists_runs_and_physical_starts(tmp_path):
    model = m.Model(
        m.System(),
        m.Observation("test", ("x",), lambda x: -0.5 * (x - 2) ** 2),
        priors={"x": m.Normal(0.0, 1.0)},
    )
    project = m.Project(tmp_path)
    optimum = model.optimize({"x": -0.3}, save=project)
    assert optimum.success
    result = model.nuts(
        optimum, save=project, num_warmup=12, num_samples=10, num_chains=1, progress_bar=False, seed=241
    )
    assert project.run_for(optimum).path == project[1].path
    assert project.run_for(result).path == project[2].path
    project = m.Project(tmp_path)
    with pytest.raises(ValueError, match="run_id"):
        project.run_for(result)
    assert project[1].start(model) == optimum.init_param
    assert project[2].info["inputs"] == [{"run": "001"}]
    assert project[2].settings["config"]["seed"] == 241
    assert project[2].diagnostics["divergences"] == result.divergences
    assert "002  nuts" in project.summary()
    assert project.compare(1, 2) == {}
    assert (project["002"].path / "chains").is_dir()
    samples, weights = project[2].posterior()
    assert weights is None
    np.testing.assert_array_equal(samples["x"], result.samples["x"])
    assert project[2].start(model, index=1)["x"] == samples["x"][0, 1]
    with pytest.raises(ValueError, match="explicit draw"):
        project[2].start(model)
    with pytest.raises(ValueError, match="unknown"):
        model.optimize({"invalid": 1.0}, save=project)
    assert [r["status"] for r in project.history()] == ["complete", "complete", "failed"]
    with pytest.raises(ValueError, match="not complete"):
        project[3].posterior()
    reopened = m.Project(tmp_path)
    updated = m.Model(model.system, *model.observations, priors={"x": m.Normal(0.0, 2.0)})
    updated.optimize(project[2].start(updated, index=4), save=reopened)
    assert reopened[4].info["inputs"] == [{"run": "002", "index": 4}]
    assert set(reopened.compare(1, 4)) == {"priors"}
    np.testing.assert_array_equal(reopened[2].posterior()[0]["x"], result.samples["x"])


def test_constraint_and_consistent_reference_epoch(tmp_path):
    disk = m.Constraint("support", ("piEN", "piEE"), lambda n, e: n * n + e * e < 1.0)

    def make(epoch):
        lens = m.MicrolensModel(parallax=True, t_ref=epoch)
        return m.Model(
            m.System(lens),
            m.Photometry(event(9000.0)),
            disk,
            fixed={**FIXED, "t0": 9000.0},
            priors={"piEN": m.Normal(0.0, 1.0), "piEE": m.Normal(0.0, 1.0)},
        )

    model = make(9000.0)
    target = model.compile({"piEN": 0.2, "piEE": 0.3})
    assert target.check_gradients().finite
    assert np.isneginf(target.log_density(target.encode({"piEN": 1.0, "piEE": 0.3})))
    project = m.Project(tmp_path)
    model.optimize(target=target, maxiter=2, save=project)
    with pytest.raises(ValueError, match="parallax frame"):
        project[1].start(make(9001.0))


def test_approximations_and_saved_draws(tmp_path):
    model = m.Model(m.System(), m.Photometry(event()), fixed=FIXED, priors={"t0": m.Normal(0.0, 0.3)})
    project = m.Project(tmp_path)
    fisher = model.fisher({"t0": 0.01}, save=project, num_draws=4)
    svi = model.svi(fisher, num_steps=3, num_draws=4, batch_size=2, save=project)
    for i, result in enumerate((fisher, svi), start=1):
        np.testing.assert_array_equal(project[i].posterior()[0]["t0"], result.samples["t0"])


def test_shared_target_nuts_to_smc(tmp_path):
    model = m.Model(
        m.System(),
        m.Observation("obs", ("x", "y"), lambda x, y: -2.0 * (x * x - 1.0) ** 2 - 0.5 * y * y),
        priors={"x": m.Normal(0.0, 1.0), "y": m.Normal(0.0, 1.0)},
    )
    target = model.compile({"x": -1.0, "y": 0.0})
    project = m.Project(tmp_path)
    branches = [
        model.nuts(
            {"x": x},
            target=target,
            num_chains=1,
            num_warmup=24,
            num_samples=24,
            seed=246 + i,
            save=project,
            progress_bar=False,
        )
        for i, x in enumerate((-1.0, 1.0))
    ]
    result = model.smc(
        branch_results=branches,
        num_particles=24,
        flow_steps=5,
        posterior_sweeps=1,
        seed=321,
        progress_bar=False,
        save=project,
    )
    assert result.branch_results[0] is branches[0]
    assert project[3].info["inputs"] == [{"run": "001"}, {"run": "002"}]
    for alternate, expected in ((False, result), (True, result.recycled)):
        samples, weights = project[3].posterior(recycled=alternate)
        np.testing.assert_array_equal(weights, expected.weights)
        np.testing.assert_array_equal(samples["x"], expected.samples["x"])
        np.testing.assert_allclose(weights.sum(), 1.0)


def test_stellar_relation_without_a_galactic_provider():
    def radius(flux):
        return jnp.log(0.003 * jnp.sqrt(flux["I"])), 0.1

    phot = m.Photometry(
        event(), flux="joint", reference="I", source=m.LogNormal(1.0, 0.3), blend=m.Normal(0.0, 1.0)
    )
    model = m.Model(m.System(theta_star=radius), phot, fixed={**FIXED, "t0": 0.0})
    assert model.describe()["owners"]["theta_star"] == "stellar"
    target = model.compile({"Fs_I": 1.0, "Fs_V": 0.7, "Fb_I": 0.1, "Fb_V": 0.1})
    assert target.check_gradients().finite
    assert float(target.decode(target.initial_position)["theta_star"]) == pytest.approx(0.003)
