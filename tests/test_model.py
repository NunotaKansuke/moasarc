import math

import numpy as np
import pytest

import moasarc


def test_model_transforms_priors_and_reparameterization():
    model = moasarc.Model()
    model.param("scale", moasarc.LogUniform(1.0, 100.0))
    block = model.reparam(("x", "y"))
    block.param("radius", moasarc.Uniform(0.1, 2.0))
    block.param("angle", moasarc.Uniform(-math.pi, math.pi))

    @block.transform
    def polar(radius, angle):
        return {"x": radius * math.cos(angle), "y": radius * math.sin(angle)}

    @block.log_jacobian
    def polar_jacobian(radius, angle):
        del angle
        return math.log(radius)

    @model.prior
    def centered(x, y, **_):
        return -0.5 * (x * x + y * y)

    theta = [math.log(10.0), 0.5, 0.25]
    values = model.physical_values(theta)
    assert values["scale"] == pytest.approx(10.0)
    assert values["x"] == pytest.approx(0.5 * math.cos(0.25))
    assert model.param_names == ["scale", "radius", "angle"]
    assert model.transforms == ["log", "identity", "identity"]

    expected = (
        -math.log(math.log(100.0))  # LogUniform + log Jacobian cancel -log(scale)
        - math.log(1.9)
        - math.log(2.0 * math.pi)
        + math.log(0.5)
        - 0.5 * 0.5**2
    )
    assert model.log_prob(theta) == pytest.approx(expected)


def test_predict_profiles_dataset_fluxes_without_a_plotting_dependency():
    time = np.array([0.0, 1.0, 2.0])
    magnification = np.array([1.0, 1.5, 2.0])
    data = moasarc.LightCurveData(
        time,
        12.0 * magnification + 3.0,
        np.full(3, 0.1),
        name="F146",
    )

    def curve(times, _values):
        return 1.0 + 0.5 * np.asarray(times)

    model = moasarc.Model(light_curve=curve, data=data)
    prediction = model.predict([], flux="profile")
    fitted = prediction["F146"]

    assert isinstance(fitted, moasarc.LightCurvePrediction)
    assert fitted.source_flux == pytest.approx(12.0)
    assert fitted.blend_flux == pytest.approx(3.0)
    assert np.allclose(fitted.magnification, magnification)
    assert np.allclose(fitted.flux, data.flux)


def test_guards_run_before_expensive_components_and_batch_is_used():
    class BatchEngine:
        def __init__(self):
            self.batch_sizes = []

        def log_likelihood(self, values):
            return -0.5 * values["x"] ** 2

        def log_likelihood_batch(self, values):
            self.batch_sizes.append(len(values))
            return [self.log_likelihood(row) for row in values]

    engine = BatchEngine()
    model = moasarc.Model(engine=engine)
    model.param("x", moasarc.Uniform(-2.0, 2.0))

    @model.guard
    def positive(x):
        return x > 0.0

    result = model.log_prob_batch([[-1.0], [0.5], [1.5]])
    assert result[0] == float("-inf")
    assert np.isfinite(result[1:]).all()
    assert engine.batch_sizes == [2]

    engine.batch_sizes.clear()
    batch_model = moasarc.Model(engine=engine)
    batch_model.param("x", moasarc.Uniform(-2.0, 2.0))
    moasarc.optimize.DifferentialEvolution(
        population_size=8, max_iterations=3, seed=2
    ).maximize(batch_model)
    assert engine.batch_sizes == [8, 8, 8, 8]


def test_gapmoe_protocol_uses_batch_and_physical_draw():
    class FakeGapmoe:
        names = ("tE", "piEN")

        def __init__(self):
            self.batch_sizes = []

        def log_density(self, theta, *, context=None):
            return -sum(value * value for value in theta) * context["scale"]

        def log_density_batch(self, theta, *, context=None):
            self.batch_sizes.append(len(theta))
            return [self.log_density(row, context=context) for row in theta]

        def is_valid(self, theta, *, context=None):
            return theta[0] > 0.0

        def sample_physical(self, theta, *, context=None, rng=None):
            del rng
            return {"ML": theta[0] * context["scale"], "DL": 4.0}

    galaxy = FakeGapmoe()
    model = moasarc.Model()
    model.param("tE", moasarc.Uniform(1.0, 100.0))
    model.param("piEN", moasarc.Uniform(-1.0, 1.0))
    model.galactic_prior(galaxy, context={"scale": 2.0})

    rows = [[10.0, 0.1], [20.0, -0.2]]
    values = model.log_prob_batch(rows)
    assert np.isfinite(values).all()
    assert galaxy.batch_sizes == [2]
    physical = model.sample_physical(rows[0])
    assert physical["ML"] == pytest.approx(20.0)
    assert physical["DL"] == pytest.approx(4.0)


def test_gapmoe_batch_preserves_is_valid_filter():
    class ValidatedGapmoe:
        names = ("x",)

        def log_density(self, theta, *, context=None):
            return -theta[0] ** 2

        def log_density_batch(self, theta, *, context=None):
            return [self.log_density(row, context=context) for row in theta]

        def is_valid(self, theta, *, context=None):
            return theta[0] > 0.0

    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-1.0, 1.0))
    model.galactic_prior(ValidatedGapmoe())
    assert model.log_prob([-0.5]) == float("-inf")
    assert model.log_prob_batch([[-0.5], [0.5]])[0] == float("-inf")


def _linear_curve(times, params):
    return 1.0 + params["slope"] * np.asarray(times)


def test_light_curve_likelihood_profiles_flux_and_exposes_context():
    time = np.linspace(-1.0, 1.0, 9)
    magnification = _linear_curve(time, {"slope": 0.3})
    data = moasarc.Dataset(time, 120.0 * magnification + 7.0, np.ones(9), "survey")
    model = moasarc.Model(light_curve=_linear_curve, data=data)
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.likelihood("gaussian", flux="fit")
    seen = {}

    @model.prior(priority=200)
    def flux_prior(context):
        seen.update(context.fluxes["survey"])
        return 0.0

    value = model.log_prob([0.3])
    assert np.isfinite(value)
    assert seen == pytest.approx({"Fs": 120.0, "Fb": 7.0})
    assert model.fluxes([0.3])["survey"] == pytest.approx(
        {"Fs": 120.0, "Fb": 7.0}
    )
    assert model.n_data == 9
    assert np.max(np.abs(model.residuals([0.3]))) < 1.0e-10


def test_light_curve_sampled_flux_and_marginalized_flux_are_distinct():
    time = np.linspace(-1.0, 1.0, 8)
    magnification = _linear_curve(time, {"slope": 0.2})
    flux = 50.0 * magnification + 4.0 + np.linspace(-0.2, 0.2, len(time))
    data = moasarc.Dataset(time, flux, np.ones(8), "tiny")

    sampled = moasarc.Model(light_curve=_linear_curve, data=data)
    sampled.param("slope", moasarc.Uniform(-1.0, 1.0))
    sampled.param("Fs_tiny", moasarc.Uniform(0.0, 100.0))
    sampled.param("Fb_tiny", moasarc.Uniform(-20.0, 20.0))
    sampled.likelihood("gaussian", flux="sample")
    assert np.isfinite(sampled.log_prob([0.2, 50.0, 4.0]))

    marginalized = moasarc.Model(light_curve=_linear_curve, data=data)
    marginalized.param("slope", moasarc.Uniform(-1.0, 1.0))
    marginalized.likelihood("gaussian", flux="marginalize")
    fitted = moasarc.Model(light_curve=_linear_curve, data=data)
    fitted.param("slope", moasarc.Uniform(-1.0, 1.0))
    fitted.likelihood("gaussian", flux="fit")
    assert marginalized.log_prob([0.2]) != pytest.approx(fitted.log_prob([0.2]))


def test_light_curve_nonfinite_magnification_is_rejected_for_sampled_flux():
    def invalid_curve(times, values):
        del values
        return np.full_like(times, np.nan, dtype=float)

    data = moasarc.Dataset([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    model = moasarc.Model(light_curve=invalid_curve, data=data)
    model.param("Fs_data", moasarc.Uniform(0.0, 10.0))
    model.param("Fb_data", moasarc.Uniform(-10.0, 10.0))
    model.likelihood("gaussian", flux="sample")

    assert model.log_prob([1.0, 0.0]) == float("-inf")
    assert model.log_prob_batch([[1.0, 0.0]]) == [float("-inf")]


def test_light_curve_uses_backend_parameter_batch_fast_path():
    class BatchCurve:
        def __init__(self):
            self.calls = []

        def __call__(self, times, values):
            return 1.0 + values["slope"] * np.asarray(times)

        def magnification_batch(self, times, values):
            self.calls.append(len(values))
            return np.asarray([self(times, row) for row in values])

    curve = BatchCurve()
    time = np.linspace(-1.0, 1.0, 6)
    data = moasarc.Dataset(time, 10.0 * (1.0 + 0.2 * time) + 3.0, np.ones(6))
    model = moasarc.Model(light_curve=curve, data=data)
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.likelihood("gaussian")

    assert np.isfinite(model.log_prob_batch([[0.1], [0.2], [0.3]])).all()
    assert curve.calls == [3]


def test_theta_star_and_galactic_density_are_jointly_jitted():
    jnp = pytest.importorskip("jax.numpy")

    class Galaxy:
        names = ("tE",)

        @staticmethod
        def log_density(theta, *, context=None):
            return -0.5 * (theta[0] * context["thS"]) ** 2

        @staticmethod
        def sample_physical(theta, *, context=None, rng=None):
            del rng
            return {"ML": theta[0] * context["thS"]}

        @staticmethod
        def log_density_and_physical(theta, *, uniforms, context=None):
            del uniforms
            value = -0.5 * (theta[0] * context["thS"]) ** 2
            return value, {"ML": theta[0] * context["thS"]}

    time = np.linspace(-1.0, 1.0, 8)
    data = moasarc.Dataset(time, 100.0 * (1.0 + 0.2 * time) + 5.0, np.ones(8), "x")
    model = moasarc.Model(light_curve=_linear_curve, data=data)
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.param("tE", moasarc.Uniform(1.0, 100.0))
    model.likelihood("gaussian", flux="fit")

    @model.theta_star(samples=8, seed=3)
    def theta_star(fluxes):
        return jnp.log(fluxes["x"]["Fs"] * 1.0e-3), jnp.asarray(0.0)

    model.galactic_prior(Galaxy(), context={})
    value = model.log_prob_batch([[0.2, 10.0], [0.2, 20.0]])
    parameter_prior = -math.log(2.0) - math.log(99.0)
    assert value == pytest.approx(
        [parameter_prior - 0.5, parameter_prior - 2.0], rel=2.0e-6
    )
    physical = model.sample_physical([0.2, 10.0], rng=np.random.default_rng(4))
    assert physical["thetaS"] == pytest.approx(0.1, rel=1.0e-5)
    assert physical["ML"] == pytest.approx(1.0, rel=1.0e-5)
    batch_physical = model.sample_physical_batch(
        [[0.2, 10.0], [0.2, 20.0]], rng=np.random.default_rng(5)
    )
    assert [row["ML"] for row in batch_physical] == pytest.approx([1.0, 2.0])


def test_theta_star_joint_validity_receives_each_theta_star_node():
    jnp = pytest.importorskip("jax.numpy")

    class Galaxy:
        names = ("tE",)

        @staticmethod
        def is_valid(theta, *, context=None):
            return (theta[0] > 15.0) & (context["thS"] > 0.05)

        @staticmethod
        def log_density(theta, *, context=None):
            return -0.5 * (theta[0] * context["thS"]) ** 2

    time = np.linspace(-1.0, 1.0, 8)
    data = moasarc.Dataset(
        time, 100.0 * (1.0 + 0.2 * time) + 5.0, np.ones(8), "x"
    )
    model = moasarc.Model(light_curve=_linear_curve, data=data)
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.param("tE", moasarc.Uniform(1.0, 100.0))
    model.likelihood("gaussian", flux="fit")

    @model.theta_star(samples=8, seed=3)
    def theta_star(fluxes):
        return jnp.log(fluxes["x"]["Fs"] * 1.0e-3), jnp.asarray(0.0)

    model.galactic_prior(Galaxy(), context={})
    assert model.log_prob_batch([[0.2, 10.0]])[0] == float("-inf")
    assert np.isfinite(model.log_prob_batch([[0.2, 20.0]])[0])


def test_source_physical_prior_passes_multiband_flux_nodes_to_galaxy():
    jnp = pytest.importorskip("jax.numpy")

    class Galaxy:
        names = ("tE",)

        @staticmethod
        def log_density(theta, *, context=None, magnitudes=None):
            del theta, context, magnitudes
            return -jnp.inf

        @staticmethod
        def log_joint_density(theta, *, context=None, magnitudes=None):
            return -0.5 * (
                theta[0] * context["thS"]
                + magnitudes["F087mag"] - magnitudes["F146mag"]
            ) ** 2

    time = np.linspace(-1.0, 1.0, 8)
    data = moasarc.Dataset(time, 100.0 * (1.0 + 0.2 * time) + 5.0, np.ones(8), "x")
    model = moasarc.Model(light_curve=_linear_curve, data=data)
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.param("tE", moasarc.Uniform(1.0, 100.0))
    model.likelihood("gaussian", flux="marginalize")

    def relation(fluxes):
        source = fluxes["x"]["Fs"]
        return (
            jnp.log(source * 1.0e-3),
            jnp.asarray(0.0),
            {"F087mag": 20.0 - 2.5 * jnp.log10(source), "F146mag": jnp.asarray(19.0)},
        )

    model.source_physical_prior(Galaxy(), relation, context={}, samples=8, seed=11)

    values = model.log_prob_batch([[0.2, 10.0], [0.2, 20.0]])
    assert np.isfinite(values).all()


def test_jax_component_compiles_whole_walker_batch():
    jnp = pytest.importorskip("jax.numpy")
    component = moasarc.JaxComponent(
        lambda row: -0.5 * jnp.sum(row * row), ("x", "y")
    )
    model = moasarc.Model(engine=component)
    model.param("x", moasarc.Uniform(-2.0, 2.0))
    model.param("y", moasarc.Uniform(-2.0, 2.0))
    values = model.log_prob_batch([[0.0, 0.0], [1.0, 2.0]])
    normalization = -2.0 * math.log(4.0)
    assert values == pytest.approx([normalization, normalization - 2.5])


def test_fully_compiled_jax_problem_runs_native_sampler():
    jnp = pytest.importorskip("jax.numpy")
    problem = moasarc.JaxProblem(
        lambda theta: -0.5 * jnp.sum(theta * theta),
        [(-4.0, 4.0), (-4.0, 4.0)],
        names=("x", "y"),
    ).warmup(batch_size=6)
    values = problem.log_prob_batch([[0.0, 0.0], [1.0, 2.0]])
    assert values == pytest.approx([0.0, -2.5])
    chain = moasarc.sample.EnsembleSampler(nwalkers=6, seed=1).run(
        problem, nsteps=4
    )
    assert chain.get_samples(flat=False).shape == (4, 6, 2)


def test_native_array_crosses_dlpack_boundary_into_jax():
    jax = pytest.importorskip("jax")
    array = np.arange(12.0).reshape(3, 4)
    converted = moasarc.as_jax_array(array)
    converted.block_until_ready()
    np.testing.assert_array_equal(np.asarray(converted), array)
    assert converted.device == jax.devices("cpu")[0]


def test_native_sampler_streams_checkpoint_chunks_to_hdf5(tmp_path):
    pytest.importorskip("h5py")
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-3.0, 3.0))

    @model.likelihood
    def gaussian(x):
        return -0.5 * x * x

    destination = tmp_path / "streamed.h5"
    sampler = moasarc.sample.EnsembleSampler(nwalkers=6, seed=23)
    with moasarc.HDF5Backend(destination, chunk_steps=3) as backend:
        state = sampler.run_to_backend(
            model, backend, nsteps=11, burnin=2, checkpoint_steps=3
        )
    chain = moasarc.load_chain(destination)
    assert chain.get_samples(flat=False).shape == (11, 6, 1)
    assert chain.get_log_prob(flat=False).shape == (11, 6)
    assert chain.param_names == ["x"]
    assert chain.acceptance_fraction == pytest.approx(state.acceptance_fraction)


def test_model_runs_through_native_optimizer_and_sampler():
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-5.0, 5.0))

    @model.likelihood
    def gaussian(x):
        return -0.5 * ((x - 1.25) / 0.5) ** 2

    result = moasarc.optimize.DifferentialEvolution(
        population_size=12, max_iterations=80, seed=4
    ).maximize(model)
    assert result.position[0] == pytest.approx(1.25, abs=1.0e-3)

    chain = moasarc.sample.EnsembleSampler(nwalkers=12, seed=8).run(
        model, nsteps=20, burnin=5
    )
    assert chain.get_chain().shape == (20, 12, 1)
    assert chain.param_names == ["x"]


@pytest.mark.parametrize(
    "optimizer",
    [
        lambda: moasarc.optimize.NelderMead([3.0], max_iterations=300, tolerance=1.0e-8),
        lambda: moasarc.optimize.Powell([3.0], max_iterations=300, tolerance=1.0e-8),
        lambda: moasarc.optimize.CMAES([3.0], sigma=0.3, max_iterations=200, tolerance=1.0e-5, seed=3),
    ],
)
def test_local_optimizers_use_an_informed_optimizer_space_start(optimizer):
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-5.0, 5.0))

    @model.likelihood
    def gaussian(x):
        return -0.5 * ((x - 1.25) / 0.5) ** 2

    result = optimizer().maximize(model)
    assert result.converged is True
    assert result.position[0] == pytest.approx(1.25, abs=2.0e-3)


def test_levenberg_marquardt_minimizes_profiled_light_curve_residuals():
    time = np.linspace(-1.0, 1.0, 15)

    def curved_curve(times, params):
        return 1.0 + params["slope"] * np.asarray(times) + 0.5 * np.asarray(times)**2

    flux = 120.0 * curved_curve(time, {"slope": 0.3}) + 7.0
    model = moasarc.Model(
        light_curve=curved_curve,
        data=moasarc.Dataset(time, flux, np.ones_like(time), "survey"),
    )
    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.likelihood("gaussian", flux="fit")

    result = moasarc.optimize.LevenbergMarquardt(
        [0.1], max_iterations=100
    ).maximize(model)
    assert result.converged is True
    assert result.position[0] == pytest.approx(0.3, abs=1.0e-7)


def test_cmaes_learns_a_correlated_two_dimensional_basin():
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-5.0, 5.0))
    model.param("y", moasarc.Uniform(-5.0, 5.0))

    @model.likelihood
    def correlated(x, y):
        return -0.5 * ((x - 1.0) / 0.3) ** 2 - 0.5 * ((y - x - 0.5) / 0.05) ** 2

    result = moasarc.optimize.CMAES(
        [-2.0, -1.0], sigma=0.3, max_iterations=300, tolerance=1.0e-5, seed=9
    ).maximize(model)
    assert result.converged is True
    assert result.position == pytest.approx([1.0, 1.5], abs=3.0e-3)


def test_minuit_maximizes_a_model_when_iminuit_is_installed():
    pytest.importorskip("iminuit")
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-5.0, 5.0))

    @model.likelihood
    def gaussian(x):
        return -0.5 * ((x - 1.25) / 0.5) ** 2

    result = moasarc.optimize.Minuit([3.0], max_calls=500).maximize(model)
    assert result.converged is True
    assert result.position[0] == pytest.approx(1.25, abs=1.0e-5)


def test_sampler_rejects_an_initial_ensemble_with_no_finite_points():
    class Impossible:
        optimizer_bounds = [(-1.0, 1.0)]

        def n_params(self):
            return 1

        def log_prob(self, theta):
            return float("-inf")

        def log_prob_batch(self, rows):
            return [float("-inf")] * len(rows)

    with pytest.raises(RuntimeError, match="no finite log probability"):
        moasarc.sample.EnsembleSampler(nwalkers=4, seed=1).run(
            Impossible(), nsteps=1
        )


def test_optimizer_reports_maximum_iterations_as_not_converged():
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-1.0, 1.0))
    result = moasarc.optimize.DifferentialEvolution(
        population_size=4, max_iterations=1, seed=2
    ).maximize(model)
    assert result.converged is False


def test_native_chain_diagnostics_selection_and_hdf5_roundtrip(tmp_path):
    pytest.importorskip("h5py")
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-3.0, 3.0))

    @model.likelihood
    def gaussian(x):
        return -0.5 * x * x

    chain = moasarc.sample.EnsembleSampler(nwalkers=12, seed=17).run(
        model, nsteps=64, burnin=8
    )
    assert chain.get_samples(flat=False, discard=4, thin=2).shape == (30, 12, 1)
    assert chain.get_log_prob(flat=True, discard=4, thin=2).shape == (360,)
    assert len(chain.tau()) == 1
    assert np.isfinite(chain.ess()[0])
    assert set(chain.summary()["x"]) == {"median", "lo", "hi", "mean", "std"}

    physical = moasarc.materialize_physical(
        chain, model, rng=np.random.default_rng(2), chunk_size=32
    )
    assert physical.get_physical(flat=False)["x"].shape == (64, 12)
    path = tmp_path / "chain.h5"
    moasarc.save_chain(physical, path, metadata={"event": "test"})
    loaded, metadata = moasarc.load_chain(path, return_metadata=True)
    np.testing.assert_array_equal(loaded.get_samples(flat=False), chain.get_samples(flat=False))
    np.testing.assert_array_equal(
        loaded.get_physical(flat=False)["x"], physical.get_physical(flat=False)["x"]
    )
    assert metadata == {"event": "test"}
