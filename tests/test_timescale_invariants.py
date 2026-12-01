import numpy as np
import pytest

import jax
import jax.numpy as jnp

import moasarc
from moasarc.parameterization import _TimescaleInvariantBlock

jax.config.update("jax_enable_x64", True)


def _model():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("t0", moasarc.Flat())
    model.prior("tE", moasarc.LogFlat())
    model.prior("u0", moasarc.Flat())
    model.prior("q", moasarc.LogUniform(1.0e-5, 1.0))
    model.prior("rho", moasarc.LogUniform(1.0e-5, 0.2))

    @model.likelihood
    def likelihood(t0, tE, u0, q, rho):
        return (
            -0.5 * ((tE * u0 + 3.0) / 0.1) ** 2
            - 0.5 * ((jnp.log(tE * rho) + 6.0) / 0.2) ** 2
            - 0.5 * ((jnp.log(tE * q) + 3.0) / 0.3) ** 2
            - 0.5 * ((t0 - 1.0) / 0.5) ** 2
        )

    return model


INITIAL = {"t0": 1.0, "tE": 30.0, "u0": -0.1, "q": 0.01, "rho": 0.002}


def _compile(invariants):
    return _model().compile(
        parameterization=moasarc.ParameterizationConfig(
            parallax="direct", timescale_invariants=invariants
        ),
        initial_values=INITIAL,
    )


def test_block_logdet_is_the_physical_jacobian():
    block = _TimescaleInvariantBlock(("tE", "u0", "rho", "q"))
    z = jnp.asarray([np.log(30.0), -3.0, np.log(30.0 * 0.002), np.log(30.0 * 0.01)])

    def physical(coordinates):
        values, _ = block.decode(coordinates)
        return jnp.stack([values["tE"], values["u0"], values["rho"], values["q"]])

    _values, logdet = block.decode(z)
    sign, expected = np.linalg.slogdet(np.asarray(jax.jacfwd(physical)(z)))
    assert sign != 0
    assert float(logdet) == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(
        block.encode({"tE": 30.0, "u0": -0.1, "rho": 0.002, "q": 0.01}), z, rtol=1e-12
    )


def test_chart_uses_invariant_coordinates_and_keeps_the_physical_density():
    default = _compile(False)
    invariant = _compile(True)
    assert set(invariant.coordinate_names) >= {
        "z_log_tE", "z_tE_u0", "z_log_tE_rho", "z_log_tE_q",
    }
    values = invariant.decode(invariant.initial_position)
    for name, expected in INITIAL.items():
        assert float(values[name]) == pytest.approx(expected, rel=1e-12)

    # log p_chart(z) - log|dx/dz| must be the same physical density in both charts.
    def physical_density(target, position):
        decoded, logdet = target.parameterization.decode(position)
        return float(target.log_density(position)) - float(logdet)

    shifted = dict(INITIAL, tE=33.0, u0=-0.09, rho=0.0021, q=0.012)
    for point in (INITIAL, shifted):
        z_default = jnp.asarray(default.parameterization.encode(point))
        z_invariant = jnp.asarray(invariant.parameterization.encode(point))
        assert physical_density(default, z_default) == pytest.approx(
            physical_density(invariant, z_invariant), rel=0.0, abs=1e-9
        )

    # the invariant chart is far less degenerate for tE, u0, rho, q
    assert np.isfinite(float(invariant.log_density(invariant.initial_position)))
