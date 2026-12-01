import numpy as np
import pytest

import jax
import jax.numpy as jnp

import moasarc
from moasarc.parameterization import (
    fit_conditional_parallax,
    galactic_tangent_basis,
)


def test_scalar_supports_are_parameterized_by_moasarc():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("location", moasarc.Normal(2.0, 0.5))
    model.prior("scale", moasarc.LogUniform(0.1, 10.0))
    model.prior("fraction", moasarc.Uniform(0.0, 1.0))

    @model.likelihood
    def likelihood(location, scale, fraction):
        return -0.5 * ((location - 2.2) / scale) ** 2 + jnp.log(fraction)

    target = model.compile()
    values = target.decode(target.initial_position)
    assert values["location"] == pytest.approx(2.0)
    assert values["scale"] == pytest.approx(1.0)
    assert values["fraction"] == pytest.approx(0.5)
    assert target.coordinate_names == (
        "z_location",
        "z_log_bounded_scale",
        "z_bounded_fraction",
    )
    assert target.check_gradients().finite


def test_free_form_reparameterization_is_removed():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    with pytest.raises(TypeError, match="managed by moasarc"):
        model.prior("tE", moasarc.LogUniform(1.0, 100.0), transform="log")
    model.prior("tE", moasarc.LogUniform(1.0, 100.0))
    with pytest.raises(AttributeError, match="removed"):
        model.reparam("tE")


def test_compile_accepts_physical_initial_values_without_fixing_them():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    assert not hasattr(model, "set_param")
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * x**2

    target = model.compile(initial_values={"x": 2.5})
    assert target.decode(target.initial_position)["x"] == pytest.approx(2.5)
    assert model.param_names == ["x"]


def test_compile_accepts_a_complete_initial_value_mapping():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))
    model.prior("y", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x, y):
        return -0.5 * (x**2 + y**2)

    target = model.compile(initial_values={"x": 1.5, "y": -2.0})
    values = target.decode(target.initial_position)
    assert values["x"] == pytest.approx(1.5)
    assert values["y"] == pytest.approx(-2.0)


def test_initial_values_are_strictly_sampled_parameter_initialization():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Uniform(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * x**2

    with pytest.raises(ValueError, match="strictly inside"):
        model.compile(initial_values={"x": 1.5})

    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))
    model.fixed("y", 2.0)

    @model.likelihood
    def likelihood_with_fixed(x, y):
        return -0.5 * (x - y) ** 2

    with pytest.raises(ValueError, match="unknown model parameters: y"):
        model.compile(initial_values={"y": 3.0})


def test_decoded_hmc_samples_exclude_fixed_parameters():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))
    model.fixed("offset", 2.0)

    @model.likelihood
    def likelihood(x, offset):
        return -0.5 * (x - offset) ** 2

    target = model.compile()
    positions = np.broadcast_to(target.initial_position, (1, 3, target.dimension))
    assert set(target.decode_samples(positions)) == {"x"}


def test_lb_logpolar_chart_is_single_turn_and_has_the_correct_jacobian():
    event = moasarc.Event("", sky=moasarc.SkyCoord(267.0, -34.0))
    model = moasarc.BayesModel(
        event=event, microlensing=moasarc.MicrolensModel()
    )
    model.prior("piEN", moasarc.Normal(0.0, 1.0))
    model.prior("piEE", moasarc.Normal(0.0, 1.0))
    @model.likelihood
    def likelihood(piEN, piEE):
        return -0.5 * (piEN**2 + piEE**2)

    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(parallax="lb_logpolar"),
        initial_values={"piEN": 0.12, "piEE": -0.07},
    )
    position = jnp.asarray([0.35, -0.8])
    decoded, logdet = target.parameterization.decode(position)
    physical = jnp.stack((decoded["piEN"], decoded["piEE"]))
    jacobian = jax.jacrev(
        lambda z: jnp.stack(
            tuple(target.parameterization.decode(z)[0][name] for name in ("piEN", "piEE"))
        )
    )(position)
    assert float(logdet) == pytest.approx(
        float(jnp.linalg.slogdet(jacobian)[1]), rel=2e-6
    )
    roundtrip = target.encode({"piEN": float(physical[0]), "piEE": float(physical[1])})
    np.testing.assert_allclose(roundtrip, position, rtol=2e-6, atol=2e-6)


def test_integer_hmc_configuration_is_validated_before_numpyro():
    with pytest.raises(ValueError, match="max_tree_depth must be an integer"):
        moasarc.hmc.NUTSConfig(max_tree_depth=10.5)
    with pytest.raises(ValueError, match="step_size must be positive"):
        moasarc.hmc.NUTSConfig(step_size=0.0)
    with pytest.raises(ValueError, match="potential_evaluation"):
        moasarc.hmc.NUTSConfig(potential_evaluation="unknown")
    with pytest.raises(ValueError, match="conditional_harmonics"):
        moasarc.ParameterizationConfig(conditional_harmonics=3.5)


def test_mb21333_galactic_tangent_basis_matches_handoff():
    basis = galactic_tangent_basis(267.060166666667, -34.1242666666667)
    expected = np.asarray([
        [0.8576734859695686, 0.5141947019027027],
        [0.5141947019027027, -0.8576734859695673],
    ])
    # The handoff coefficients were generated by the full astronomy stack;
    # moasarc's dependency-free IAU rotation agrees to better than 2e-8.
    np.testing.assert_allclose(basis, expected, rtol=0.0, atol=2e-8)


def test_conditional_parallax_chart_roundtrips_and_has_finite_gradient():
    rng = np.random.default_rng(4)
    phi = rng.uniform(0.0, 2.0 * np.pi, 600)
    log_radius = -2.0 + 0.25 * np.cos(phi) + rng.normal(0.0, 0.12, phi.size)
    radius = np.exp(log_radius)
    basis = galactic_tangent_basis(267.060166666667, -34.1242666666667)
    lb = np.column_stack((radius * np.cos(phi), radius * np.sin(phi)))
    ne = lb @ basis
    fitted = fit_conditional_parallax(
        ne[:, 0], ne[:, 1], basis_lb_from_ne=basis, harmonics=3
    )

    event = moasarc.Event(
        "MB21333",
        sky=moasarc.SkyCoord(267.060166666667, -34.1242666666667),
    )
    model = moasarc.BayesModel(
        event=event, microlensing=moasarc.MicrolensModel()
    )
    model.prior("piEN", moasarc.Normal(0.0, 1.0))
    model.prior("piEE", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def ring(piEN, piEE):
        return -0.5 * ((jnp.hypot(piEN, piEE) - 0.14) / 0.02) ** 2

    target = model.compile(
        parameterization=moasarc.ParameterizationConfig(
            parallax="lb_conditional", conditional_harmonics=3
        ),
        conditional_parallax=fitted,
        initial_values={"piEN": ne[0, 0], "piEE": ne[0, 1]},
    )
    physical = {"piEN": ne[20, 0], "piEE": ne[20, 1]}
    position = target.encode(physical)
    decoded = target.decode(position)
    assert decoded["piEN"] == pytest.approx(physical["piEN"], rel=2e-5)
    assert decoded["piEE"] == pytest.approx(physical["piEE"], rel=2e-5)
    value, gradient = jax.value_and_grad(target.log_density)(position)
    assert np.isfinite(value)
    assert np.all(np.isfinite(gradient))


def test_numpyro_nuts_smoke():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    result = model.nuts(
        init_param={"x": 1.0},
        num_warmup=30,
        num_samples=40,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    assert result.samples["x"].shape == (1, 40)
    assert result.adaptation["available"] is True
    assert result.adaptation["source"] == "numpyro.last_state.adapt_state"
    assert result.adaptation["step_size"] > 0.0
    inverse_mass = np.asarray(result.adaptation["inverse_mass_matrix"])
    mass = np.asarray(result.adaptation["mass_matrix"])
    assert inverse_mass.shape == (1, 1)
    np.testing.assert_allclose(mass @ inverse_mass, np.eye(1), rtol=0.0, atol=1e-12)
    assert result.attempts[-1].target.decode(
        result.attempts[-1].target.initial_position
    )["x"] == pytest.approx(1.0)
    assert abs(float(np.mean(result.samples["x"])) - 1.5) < 0.25
    assert result.divergences == 0


def test_callback_potential_reuses_compiled_value_and_gradient():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    target = model.compile()
    position = jnp.asarray([0.25], dtype=jnp.float64)
    value, gradient = jax.value_and_grad(target.callback_potential_fn)(position)
    expected_value, expected_gradient = target.value_and_grad(position)
    assert float(value) == pytest.approx(float(-expected_value), rel=0.0, abs=1e-12)
    np.testing.assert_allclose(
        np.asarray(gradient),
        np.asarray(-expected_gradient),
        rtol=0.0,
        atol=1e-12,
    )


def test_numpyro_nuts_can_use_the_inline_potential_explicitly():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    result = model.nuts(
        init_param={"x": 1.0},
        num_warmup=4,
        num_samples=4,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        potential_evaluation="inline",
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    assert result.samples["x"].shape == (1, 4)
    assert result.divergences == 0


def test_numpyro_nuts_accepts_a_fixed_diagonal_inverse_mass_matrix():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    config = moasarc.hmc.NUTSConfig(
        num_warmup=8,
        num_samples=8,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        step_size=0.05,
        inverse_mass_matrix=np.asarray([0.25]),
        adapt_mass_matrix=False,
    )
    assert not config.inverse_mass_matrix.flags.writeable
    result = moasarc.hmc.NUTS(model, config=config).run()
    assert result.samples["x"].shape == (1, 8)


def test_dense_inverse_mass_matrix_requires_dense_mass():
    with pytest.raises(ValueError, match="dense_mass=True"):
        moasarc.hmc.NUTSConfig(
            inverse_mass_matrix=np.eye(2),
            dense_mass=False,
        )


def test_numpyro_progress_is_tee_logged(tmp_path):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    progress_log = tmp_path / "nested" / "nuts.log"
    result = model.nuts(
        init_param={"x": 1.0},
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        progress_bar=True,
        progress_log_path=progress_log,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    assert result.diagnostics["potential_evaluation"] == "callback"
    assert "[moasarc] role=production" in progress_log.read_text()


def test_multi_step_integrator_keeps_the_exact_posterior():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 0.05))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 0.1) / 0.3) ** 2

    result = model.nuts(
        init_param={"x": 0.0},
        num_warmup=300,
        num_samples=600,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        multi_step=8,
        multi_step_slow_terms=("likelihood",),
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    x = np.asarray(result.samples["x"]).ravel()
    precision = 1 / 0.05**2 + 1 / 0.3**2
    mean = (0.1 / 0.3**2) / precision
    assert abs(x.mean() - mean) < 0.01
    assert abs(x.std() / precision**-0.5 - 1.0) < 0.2
    assert result.divergences == 0


def test_multi_step_validation():
    with pytest.raises(ValueError, match="multi_step"):
        moasarc.hmc.NUTSConfig(multi_step=1)


def test_multi_step_auto_plan_is_measured_and_keeps_the_posterior():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 0.05))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 0.1) / 0.3) ** 2

    result = model.nuts(
        init_param={"x": 0.0},
        num_warmup=200,
        num_samples=400,
        num_chains=1,
        progress_bar=False,
        max_retries=0,
        multi_step="auto",
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    plan = result.attempts[-1].adaptation["multi_step_plan"]
    assert plan["substeps"] >= 1
    assert {item["slow_terms"][0] if item["slow_terms"] else None
            for item in plan["candidates"]} >= {None, "likelihood"}
    x = np.asarray(result.samples["x"]).ravel()
    assert abs(x.mean() - 0.0027) < 0.01
    assert result.divergences == 0
