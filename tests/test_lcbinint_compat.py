"""Optional cross-repository backend contract test."""

import numpy as np
import pytest


def test_light_curve_backend_is_sampled_through_generic_problem_protocol():
    lcbinint = pytest.importorskip("lcbinint")
    moasarc = pytest.importorskip("moasarc")

    times = np.array([-0.5, 0.0, 0.5])
    curve = lcbinint.LightCurve()
    fixed = {"tE": 1.0, "s": 1.2, "q": 0.1, "alpha": 0.2}
    observed = curve(times, t0=0.0, u0=0.1, **fixed)

    class LightCurveProblem:
        param_names = ["t0", "u0"]
        optimizer_bounds = [(-0.25, 0.25), (0.02, 0.4)]
        transforms = ["identity", "identity"]

        @staticmethod
        def n_params():
            return 2

        @staticmethod
        def log_prob(position):
            model = curve(times, t0=position[0], u0=position[1], **fixed)
            residual = (model - observed) / 0.02
            return -0.5 * float(residual @ residual)

    problem = LightCurveProblem()
    sampler = moasarc.sample.EnsembleSampler(nwalkers=12, seed=9)
    state = sampler.init_state(problem)
    sampler.step(problem, state)
    chain = sampler.collect(problem, state)

    assert chain.get_chain().shape == (1, 12, 2)
    assert chain.param_names == problem.param_names
    assert 0.0 <= chain.acceptance_fraction <= 1.0


def test_lcbinint_light_curve_plugs_into_composable_model():
    lcbinint = pytest.importorskip("lcbinint")
    moasarc = pytest.importorskip("moasarc")

    times = np.linspace(-0.8, 0.8, 7)
    curve = lcbinint.LightCurve()
    true = {"t0": 0.0, "u0": 0.1, "tE": 1.0, "s": 1.2, "q": 0.1, "alpha": 0.2}
    magnification = curve(times, true)
    observed = 300.0 * magnification + 17.0
    data = moasarc.LightCurveData(
        times, observed, np.full(len(times), 0.5), name="tiny"
    )

    model = moasarc.Model(light_curve=curve, data=data)
    model.param("t0", moasarc.Uniform(-0.25, 0.25))
    model.param("u0", moasarc.Uniform(0.02, 0.4))
    for name in ("tE", "s", "q", "alpha"):
        model.fixed(name, true[name])
    model.likelihood("gaussian", flux="fit")

    assert model.log_prob([true["t0"], true["u0"]]) > model.log_prob([0.2, 0.3])
    result = moasarc.optimize.DifferentialEvolution(
        population_size=16, max_iterations=80, seed=12
    ).maximize(model)
    assert result.position == pytest.approx([true["t0"], true["u0"]], abs=2.0e-3)


def test_composable_model_uses_lcbinint_parameter_batch_api():
    lcbinint = pytest.importorskip("lcbinint")
    moasarc = pytest.importorskip("moasarc")

    native_curve = lcbinint.LightCurve()
    times = np.linspace(-0.5, 0.5, 5)
    fixed = {"tE": 2.0, "s": 1.2, "q": 0.1, "alpha": 0.2, "rho": 0.0}
    truth = dict(fixed, t0=0.0, u0=0.1)
    data = moasarc.Dataset(
        times, 50.0 * native_curve(times, truth) + 3.0, np.ones(5), "x"
    )

    class BatchOnlyCurve:
        def __init__(self):
            self.batch_sizes = []

        def magnification(self, *_):
            raise AssertionError("scalar magnification dispatch was used")

        def magnification_batch(self, batch_times, rows):
            self.batch_sizes.append(len(rows))
            return native_curve.magnification_batch(batch_times, rows)

    curve = BatchOnlyCurve()
    model = moasarc.Model(light_curve=curve, data=data)
    model.param("t0", moasarc.Uniform(-0.2, 0.2))
    model.param("u0", moasarc.Uniform(0.02, 0.4))
    for name, value in fixed.items():
        model.fixed(name, value)
    model.likelihood("gaussian")

    values = model.log_prob_batch([[0.0, 0.1], [0.05, 0.12], [-0.05, 0.08]])
    assert np.isfinite(values).all()
    assert curve.batch_sizes == [3]


@pytest.mark.parametrize(
    ("distribution", "flux_mode"),
    [
        ("gaussian", "fit"),
        ("gaussian", "marginalize"),
        ("student_t", "fit"),
        ("gaussian", "sample"),
        ("student_t", "sample"),
    ],
)
def test_lcbinint_fused_likelihood_matches_composed_batch(
    distribution, flux_mode
):
    lcbinint = pytest.importorskip("lcbinint")
    moasarc = pytest.importorskip("moasarc")

    curve = lcbinint.LightCurve()
    times = np.linspace(-0.7, 0.7, 17)
    rows = [
        {
            "t0": 0.01 * index,
            "u0": 0.08 + 0.01 * index,
            "tE": 8.0,
            "s": 1.2,
            "q": 0.05,
            "alpha": 0.3,
            "rho": 0.0,
            "Fs_x": 200.0 + index,
            "Fb_x": 7.0 - index,
        }
        for index in range(4)
    ]
    lens_rows = [
        {key: value for key, value in row.items() if not key.startswith(("Fs_", "Fb_"))}
        for row in rows
    ]
    flux = 200.0 * curve(times, lens_rows[0]) + 7.0
    flux += 0.03 * np.sin(np.arange(len(times)))
    error = np.full(len(times), 0.2)
    source = (
        np.asarray([row["Fs_x"] for row in rows]) if flux_mode == "sample" else None
    )
    blend = (
        np.asarray([row["Fb_x"] for row in rows]) if flux_mode == "sample" else None
    )

    magnifications = curve.magnification_batch(times, lens_rows)
    expected = moasarc._moasarc.native.light_curve_log_likelihood_batch(
        magnifications,
        flux,
        error,
        distribution,
        flux_mode,
        4.0,
        source,
        blend,
    )
    actual = curve.light_curve_log_likelihood_batch(
        times,
        flux,
        error,
        rows,
        distribution,
        flux_mode,
        4.0,
        source,
        blend,
    )
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_composable_model_prefers_lcbinint_fused_likelihood():
    lcbinint = pytest.importorskip("lcbinint")
    moasarc = pytest.importorskip("moasarc")

    native_curve = lcbinint.LightCurve()
    times = np.linspace(-0.5, 0.5, 7)
    fixed = {"tE": 2.0, "s": 1.2, "q": 0.1, "alpha": 0.2, "rho": 0.0}
    truth = dict(fixed, t0=0.0, u0=0.1)
    data = moasarc.Dataset(
        times, 50.0 * native_curve(times, truth) + 3.0, np.ones(7), "x"
    )

    class FusedOnlyCurve:
        supports_fused_light_curve_likelihood = True

        def __init__(self):
            self.calls = 0

        def magnification(self, *_):
            raise AssertionError("scalar magnification dispatch was used")

        def magnification_batch(self, *_):
            raise AssertionError("magnification matrix was materialized")

        def light_curve_log_likelihood_batch(self, *args):
            self.calls += 1
            return native_curve.light_curve_log_likelihood_batch(*args)

    engine = FusedOnlyCurve()
    model = moasarc.Model(light_curve=engine, data=data)
    model.param("t0", moasarc.Uniform(-0.2, 0.2))
    model.param("u0", moasarc.Uniform(0.02, 0.4))
    for name, value in fixed.items():
        model.fixed(name, value)
    model.likelihood("gaussian")

    result = model.log_prob_batch([[0.0, 0.1], [0.05, 0.12]])
    assert np.isfinite(result).all()
    assert engine.calls == 1
