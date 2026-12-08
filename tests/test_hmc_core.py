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


def test_uniform_parallax_amplitude_radial_chart_and_direct_density():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.uniform_parallax_amplitude(1e-4, 2)
    radial = model.compile()
    direct = model.compile(parameterization="direct")
    assert radial.coordinate_names == ("w_piEN", "w_piEE")
    assert radial.check_gradients().finite
    for north, east in [(0.003, -0.004), (-0.32, 0.24), (0., -1.7)]:
        values = {"piEN": north, "piEE": east}
        w = radial.encode(values)
        assert np.allclose(w * np.linalg.norm(w), [north, east])
        radius = np.hypot(north, east)
        expected = -np.log(np.pi * (2 - 1e-4))
        assert float(radial.log_density(w)) == pytest.approx(expected)
        assert float(direct.log_density(direct.encode(values))) == pytest.approx(
            expected - np.log(2 * radius))
        np.testing.assert_allclose(radial.value_and_grad(w)[1], 0., atol=1e-9)
    for radius in [1e-5, 2.01]:
        assert np.isneginf(radial.log_density(radial.encode({"piEN": radius, "piEE": 0})))
    with pytest.raises(ValueError, match="nonzero"):
        radial.encode({"piEN": 0, "piEE": 0})


def test_radial_square_chart_preserves_other_priors_and_declaration_order():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("piEE", moasarc.Normal(0, 2))
    model.prior("piEN", moasarc.Normal(0, 1))
    with pytest.raises(ValueError, match="declares both"):
        model.uniform_parallax_amplitude(.1, 2.)
    initial = {"piEN": -.1, "piEE": .5}
    direct = model.compile(initial_values=initial, parameterization="direct")
    radial = model.compile(initial_values=initial, parameterization="radial_square")
    assert radial.dimension == 2
    # Normal(0, 2) already contributes an affine Jacobian in the direct chart.
    _, direct_logdet = direct.parameterization.decode(direct.initial_position)
    assert float(radial.log_density(radial.initial_position)) == pytest.approx(
        float(direct.log_density(direct.initial_position) - direct_logdet)
        + np.log(2 * np.hypot(-.1, .5)))



def test_gaussian_radial_prior_origin_tail_and_physical_jacobian():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.uniform_parallax_amplitude()
    target = model.compile()
    direct = model.compile(parameterization="direct")
    assert target.parameterization.config.parallax == "gaussian_radial"
    np.testing.assert_array_equal(target.initial_position, np.zeros(2))
    base = target.build_group_potential(lambda label: False)
    np.testing.assert_allclose(base(target.initial_position), np.log(2*np.pi))
    np.testing.assert_allclose(jax.grad(base)(target.initial_position), 0.)
    for z in [np.zeros(2), np.array([1e-12, -2e-12]), np.array([-.4, .7]),
              np.array([1., -2.]), np.array([15., 20.])]:
        pos = jnp.array(z)
        value, grad = target.value_and_grad(pos)
        np.testing.assert_allclose(value, -.5 * z @ z - np.log(2*np.pi))
        np.testing.assert_allclose(grad, -z, atol=1e-14)
        values = target.decode(pos)
        radius = np.hypot(values['piEN'], values['piEE'])
        np.testing.assert_allclose(radius, -2 * np.expm1(-.5 * z @ z), atol=1e-30)
        if 0 < radius < 2:
            np.testing.assert_allclose(target.encode(values), z, atol=1e-14)
            def physical(v):
                decoded = target.decode(v)
                return jnp.array([decoded['piEN'], decoded['piEE']])
            jac = np.linalg.slogdet(jax.jacfwd(physical)(pos))[1]
            np.testing.assert_allclose(value, direct.log_density(direct.encode(values)) + jac)
    with pytest.raises(ValueError, match="below"):
        target.encode({"piEN": 2., "piEE": 0.})


@pytest.mark.parametrize("parallax", [False, True])
def test_binary_lens_priors_match_physical_declarations(parallax):
    lens = moasarc.MicrolensModel(parallax=parallax, t_ref=10. if parallax else None)
    model = moasarc.BayesModel(microlensing=lens)
    reference = moasarc.BayesModel(microlensing=lens)
    model.binary_lens_priors(t0=(8, 12), q=(1e-5, .3))
    for name, prior in {
        "t0": moasarc.Uniform(8, 12), "tE": moasarc.LogUniform(.3, 250),
        "u0": moasarc.Uniform(-1, 1), "alpha": moasarc.Uniform(-np.pi, np.pi),
        "q": moasarc.LogUniform(1e-5, .3), "s": moasarc.Uniform(.5, 2),
        "rho": moasarc.LogUniform(.0001, .1),
    }.items():
        reference.prior(name, prior)
    if parallax:
        reference.uniform_parallax_amplitude()
    actual, expected = model.compile(), reference.compile()
    assert model.param_names == reference.param_names
    assert actual.coordinate_names == expected.coordinate_names
    assert ("z_piEN" in actual.coordinate_names) == parallax
    point = actual.initial_position + .4
    for name, value in expected.decode(point).items():
        assert float(actual.decode(point)[name]) == pytest.approx(float(value))
    assert float(actual.log_density(point)) == pytest.approx(float(expected.log_density(point)))


def test_binary_lens_priors_conflict_leaves_declarations_intact():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel(parallax=True, t_ref=10))
    model.fixed("piEE", .1)
    with pytest.raises(ValueError, match="piEE"):
        model.binary_lens_priors(t0=(8, 12))
    assert model.param_names == []
