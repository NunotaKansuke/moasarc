"""Public wiring and call budgets: no sampling or numerical optimization."""
from types import SimpleNamespace
import jax
import numpy as np
import pytest
import moasarc
from moasarc import engines

P = dict(t0=0., tE=1., u0=.2, alpha=.3, s=1.2, q=.1, rho=.01)


def data(name="I", c=0.):
    return moasarc.LightCurveData(np.array([-.02, .02]), np.ones(2), np.ones(2),
                                 name=name, limb_darkening=moasarc.LimbDarkening.linear(c))


def test_bayes_model_requires_an_explicit_microlensing_model():
    with pytest.raises(TypeError, match="microlensing"):
        moasarc.BayesModel(data=data())
    with pytest.raises(TypeError, match="MicrolensModel"):
        moasarc.BayesModel(data=data(), microlensing=None)


def test_default_prepares_batch_once_and_reuses_prediction_target(monkeypatch):
    calls = []
    original = engines._resolve_plan
    def resolve(*args):
        calls.append(args[0]); return original(*args)
    monkeypatch.setattr(engines, "_resolve_plan", resolve)
    model = moasarc.BayesModel(
        data=[data(), data("R", .4)], microlensing=moasarc.MicrolensModel()
    )
    config = model.engine_diagnostics()
    assert config["engines"] == {"I": "vbm", "R": "lcbinint"}
    assert calls == ["vbm", "lcbinint"]
    assert all(d["execution"] == "batch" for d in config["datasets"].values())
    terms = model._microlensing_terms()
    for value in [P, {**P, "t0": .001}]:
        result = model.predict(value)
        assert all(np.isfinite(r.magnification).all() and r.diagnostics is None for r in result.values())
    assert model._microlensing_terms() is terms
    assert calls == ["vbm", "lcbinint"]


def _native_counter(engine, monkeypatch):
    if engine == "vbm":
        from autodiff_vbm._kernel import native_contract_call_counters

        native_contract_call_counters(reset=True)
        return native_contract_call_counters

    from lcbinint_jax import cpp_backend
    if hasattr(cpp_backend, "algebraic_boundary_batch_call_counters"):
        cpp_backend.reset_algebraic_boundary_batch_call_counters()
        return cpp_backend.algebraic_boundary_batch_call_counters

    # The experiment ABI has no runtime counters. Record each actual FFI
    # output when the compiled executable runs, including cached calls.
    counts = {"forward": 0, "jacobian": 0}
    original = cpp_backend._algebraic_boundary_batch_call

    def record(*args, include_jacobian):
        result = original(*args, include_jacobian=include_jacobian)
        key = "jacobian" if include_jacobian else "forward"

        def increment(_):
            counts[key] += 1

        jax.debug.callback(increment, result[0][0], ordered=True)
        return result

    monkeypatch.setattr(cpp_backend, "_algebraic_boundary_batch_call", record)
    return counts.copy


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_prediction_diagnostics_use_one_forward_solve(engine, monkeypatch):
    counters = _native_counter(engine, monkeypatch)
    model = moasarc.BayesModel(
        data=data(), engine=engine, microlensing=moasarc.MicrolensModel(),
        numerics=moasarc.Numerics(finite_source="point" if engine == "lcbinint" else "finite"),
    )
    ordinary = model.predict(P)["I"].magnification
    jax.block_until_ready(ordinary)
    before = counters()
    prediction = model.predict(P, diagnostics=True)["I"]
    jax.block_until_ready(prediction.magnification)
    assert counters() == {"forward": before["forward"] + 1, "jacobian": before["jacobian"]}
    np.testing.assert_array_equal(prediction.magnification, ordinary)
    assert prediction.diagnostics["status"].shape == (2,)
    if engine == "vbm" or model.engine_diagnostics()["datasets"]["I"]["abi_version"] == "lcbinint-algebraic-batch-v2":
        assert np.isnan(prediction.diagnostics["gradient_error"]).all()
    else:
        assert np.isfinite(prediction.diagnostics["gradient_error"]).all()
    model.engine_diagnostics()
    assert counters() == {"forward": before["forward"] + 1, "jacobian": before["jacobian"]}


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_public_jvp_is_one_jacobian_call(engine, monkeypatch):
    counters = _native_counter(engine, monkeypatch)
    curve = moasarc.Engine(engine).curve(numerics=moasarc.Numerics(finite_source="point" if engine == "lcbinint" else "finite"))
    times = data().time
    def value(t0):
        return curve.magnification(times, {**P, "t0": t0}).sum()
    gradient = jax.jit(jax.value_and_grad(value))
    jax.block_until_ready(gradient(0.))
    before = counters()
    result = gradient(.001)
    jax.block_until_ready(result)
    assert np.isfinite(np.array(result)).all()
    assert counters() == {"forward": before["forward"], "jacobian": before["jacobian"] + 1}


def test_dataset_controls_are_snapshotted_and_profiles_are_local():
    controls = {"I": moasarc.Numerics(tol=2e-4), "R": moasarc.Numerics(tol=3e-4)}
    model = moasarc.BayesModel(
        data=[data(), data("R", .4)], numerics=controls,
        microlensing=moasarc.MicrolensModel(),
    )
    controls["I"] = moasarc.Numerics(tol=.1)
    reports = model.engine_diagnostics()["datasets"]
    assert reports["I"]["plan"]["value_atol"] == 2e-4
    assert reports["R"]["plan"]["value_atol"] == 3e-4
    assert tuple(reports["R"]["plan"]["fixed_limb_darkening"]) == (.4, 0.)
    with pytest.raises(ValueError, match="dataset names"):
        moasarc.BayesModel(
            data=data(), numerics={}, microlensing=moasarc.MicrolensModel()
        ).predict(P)


def test_identical_dataset_configuration_shares_prepared_batch_adapter():
    model = moasarc.BayesModel(
        data=[data("A"), data("B")], microlensing=moasarc.MicrolensModel()
    )
    terms = model._microlensing_terms()
    assert terms[0].curve is terms[1].curve
    result = model.predict(P)
    np.testing.assert_array_equal(result["A"].magnification, result["B"].magnification)


@pytest.mark.parametrize("settings,match", [
    (dict(execution="batch", source_bins=32), "legacy-only"),
    (dict(execution="legacy", warn_on_uncertified=True), "require"),
    (dict(evaluation_plan=moasarc.EvaluationPlan(), tol=.1), "conflicts"),
    (dict(evaluation_plan=moasarc.EvaluationPlan(), execution="legacy"), "cannot"),
])
def test_conflicting_controls_fail_before_backend_resolution(monkeypatch, settings, match):
    def forbidden(*args):
        raise AssertionError("backend resolution should not run")
    monkeypatch.setattr(engines, "_resolve_plan", forbidden)
    with pytest.raises(ValueError, match=match):
        moasarc.Engine().curve(numerics=moasarc.Numerics(**settings))


def test_legacy_controls_keep_explicit_compatibility_route():
    plan = engines._public_plan(moasarc.Numerics(source_bins=32), moasarc.LimbDarkening())
    assert plan is None
    assert engines._public_plan(moasarc.Numerics(execution="legacy"), moasarc.LimbDarkening()) is None


def test_prepared_configuration_cannot_silently_drift():
    model = moasarc.BayesModel(data=data(), microlensing=moasarc.MicrolensModel())
    model.engine_diagnostics()
    model.numerics = moasarc.Numerics(tol=1e-3)
    with pytest.raises(RuntimeError, match="new BayesModel"):
        model.predict(P)


def test_prepared_event_cannot_silently_add_a_dataset():
    event = moasarc.Event().add(data("A"))
    model = moasarc.BayesModel(event=event, microlensing=moasarc.MicrolensModel())
    model.engine_diagnostics()
    event.add(data("B"))
    with pytest.raises(RuntimeError, match="new BayesModel"):
        model.predict(P)


def test_plan_input_is_snapshotted():
    prototype = {"value_atol": 2e-4}
    settings = moasarc.Numerics(evaluation_plan=prototype)
    prototype["value_atol"] = .2
    assert settings.evaluation_plan.value_atol == 2e-4


def test_unsupported_legacy_controls_are_not_ignored():
    with pytest.raises(ValueError, match="lcbinint-only"):
        moasarc.Engine("vbm").curve(numerics=moasarc.Numerics(source_bins=32))
    with pytest.raises(ValueError, match="require execution"):
        moasarc.Engine("lcbinint").curve(numerics=moasarc.Numerics(execution="legacy", finite_source="point"))


def test_public_two_band_example_compiles_without_sampling(monkeypatch):
    import runpy
    from pathlib import Path
    example = runpy.run_path(str(Path(__file__).parents[1] / "examples/api_pipeline.py"))
    model = example["build_model"]()
    terms = model._microlensing_terms()
    assert all(a.curve is b.curve for a, b in zip(terms, model._pending_light_curve._terms))
    def forbidden(*args):
        raise AssertionError("prepared adapters must not be resolved again")
    monkeypatch.setattr(engines, "_resolve_plan", forbidden)
    target = model.compile(initial_values={"t0": 0.})
    result = target.value_and_grad(target.initial_position)
    assert np.isfinite(np.asarray(result[0])).all() and np.isfinite(result[1]).all()
    assert model.engine_diagnostics()["engines"] == {"I": "vbm", "R": "lcbinint"}


def test_public_example_keeps_higher_order_configuration_explicit():
    import runpy
    from pathlib import Path
    example = runpy.run_path(str(Path(__file__).parents[1] / "examples/api_pipeline.py"))
    model = example["build_higher_order_configuration"]()
    assert model.microlensing.parallax is True
    assert model.microlensing.terrestrial is True
    assert model.microlensing.orbital_motion == "circular"
    assert model.microlensing.xallarap == "circular_elements"
    assert model.engine_diagnostics()['datasets']['I']['geometry']['owner'] == 'moasarc'


def test_adaptive_route_is_available_to_the_likelihood_target():
    model = moasarc.BayesModel(
        data=data(), numerics=moasarc.Numerics(finite_source="adaptive"),
        microlensing=moasarc.MicrolensModel(),
    )
    likelihood = model.likelihood("profile")
    value = likelihood.log_density(P)
    assert np.isfinite(float(value))


def test_point_mask_is_preserved_when_traced():
    model = moasarc.BayesModel(
        data=data(), numerics=moasarc.Numerics(finite_source="point" if engine == "lcbinint" else "finite"),
        microlensing=moasarc.MicrolensModel(),
    )
    curve = model._microlensing_terms()[0].curve
    assert curve._plan.finite_mask == "all_false"
    result = jax.jit(lambda t: engines.NativeM1Batch.forward_f64_v1(
        "vbm", P, t, curve._plan).method)(data().time)
    np.testing.assert_array_equal(result, [0, 0])


def test_metadata_does_not_solve(monkeypatch):
    curve = moasarc.compile_m1_curve("vbm", P, data().time, moasarc.EvaluationPlan())
    def forbidden(*args):
        raise AssertionError("metadata must not evaluate")
    monkeypatch.setattr(curve, "native", forbidden)
    assert curve.metadata()["plan_hash"] == curve.plan.plan_hash()


def test_binary_provenance_does_not_require_a_checkout_or_readelf(tmp_path, monkeypatch):
    binary = tmp_path / "extension.so"
    binary.write_bytes(b"fixture binary identity")
    module = SimpleNamespace(__file__=str(binary))
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("readelf unavailable")
    monkeypatch.setattr(engines.subprocess, "run", unavailable)
    commit, digest, build = engines._runtime_provenance(module)
    assert commit == build == "unavailable"
    assert len(digest) == 64
