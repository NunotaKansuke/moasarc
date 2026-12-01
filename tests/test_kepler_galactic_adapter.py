import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

import moasarc
from moasarc.galactic import _GalacticPriorTerm
from moasarc import orbit_physics as orbit_physics_module


def _values():
    return {
        "t0": 8000.0,
        "tE": 30.0,
        "u0": 0.02,
        "rho": 0.001,
        "q": 0.01,
        "s": 0.9,
        "alpha": 0.5,
        "piEN": 0.1,
        "piEE": 0.2,
        "g1": 0.01,
        "g2": 0.02,
        "g3": 0.03,
        "lom_szs": 0.1,
        "lom_ar": 1.2,
        "theta_star": 0.001,
    }


def test_kepler_galactic_adapter_matches_reference_physical_values():
    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(0.01, -0.02))
    values, logdet = adapter.decode_values(_values())

    assert np.isfinite(float(logdet))
    np.testing.assert_allclose(
        [float(values[name]) for name in ("ML", "DL", "DS", "mu_N", "mu_E")],
        [0.5492067881221162, 0.5696521917972024, 0.6528052910308731,
         5.447061593189488, 10.885178914468977],
        rtol=1e-12,
        atol=1e-12,
    )


def test_kepler_galactic_adapter_jacobian_is_finite_and_differentiable():
    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(0.01, -0.02))
    names = tuple(adapter.input_names)
    initial = _values()
    position = jnp.asarray([initial[name] for name in names])

    def logdet(theta):
        local = dict(initial)
        local.update(dict(zip(names, theta)))
        return adapter.decode_values(local)[1]

    value, gradient = jax.value_and_grad(logdet)(position)
    assert np.isfinite(float(value))
    assert np.all(np.isfinite(np.asarray(gradient)))


def test_kepler_galactic_adapter_uses_smooth_e_vector_coordinates():
    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(0.01, -0.02))
    assert adapter.physical_output_names[-6:] == (
        "orbital_radi", "e_p", "e_q", "cos_i", "Om_NE", "lam"
    )
    metadata = adapter.metadata()
    assert metadata["orbit_coordinate_convention"]["classical_elements"] == (
        "reporting-only; not part of the HMC Jacobian"
    )
    assert "e" not in adapter.physical_output_names
    assert "om" not in adapter.physical_output_names
    assert "nu" not in adapter.physical_output_names

    values = _values()
    orbit_adapter = moasarc.KeplerOrbitPhysicalAdapter(
        config=moasarc.KeplerOrbitAdapterConfig(
            eccentricity_mode="thermal", lom_reference_epoch=9488.0
        )
    )
    theta = jnp.asarray(
        (9488.0, np.log(20.0), 0.1, np.log(0.1), np.log(1.2), -1.0, 0.3),
        dtype=jnp.float64,
    )
    names = tuple(adapter.input_names)
    gradients = []
    eccentricities = []
    for radius in (0.0, 1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4):
        state = orbit_adapter.decode_raw(
            jnp.asarray((0.2, 0.01, -0.02, radius, 0.0), dtype=jnp.float64),
            theta,
            values["theta_star"],
            values["piEN"],
            values["piEE"],
            safe=True,
        )
        local = dict(values)
        local.update(dict(zip(
            ("g1", "g2", "g3", "lom_szs", "lom_ar"),
            np.asarray(state.gapmoe_coordinates[9:14], dtype=float),
        )))
        out, logdet = adapter.decode_values(local, safe=True)
        position = jnp.asarray([local[name] for name in names], dtype=jnp.float64)

        def objective(point):
            candidate = dict(local)
            candidate.update(dict(zip(names, point)))
            return adapter.decode_values(candidate, safe=True)[1]

        value, gradient = jax.value_and_grad(objective)(position)
        assert np.isfinite(float(logdet))
        assert np.isfinite(float(value))
        assert np.isfinite(np.asarray(gradient)).all()
        eccentricities.append(float(jnp.hypot(out["e_p"], out["e_q"])))
        gradients.append(float(jnp.linalg.norm(gradient)))

    np.testing.assert_allclose(eccentricities[0], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(gradients[:4], gradients[0], rtol=1.0e-8, atol=1.0e-8)
    assert eccentricities == sorted(eccentricities)


def test_smooth_orbit_diagnostics_agree_with_classical_elements_away_from_e_zero():
    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(0.01, -0.02))
    values = _values()
    theta = jnp.asarray([values[name] for name in adapter.input_names], dtype=jnp.float64)
    smooth, _ = adapter.decode_values(values, safe=True)
    reporting = adapter.classical_diagnostics(values)
    classical = orbit_physics_module._kepler_galactic_map_classical(
        theta,
        values["theta_star"],
        adapter.v_earth,
        config=adapter.config,
        safe=True,
    )
    np.testing.assert_allclose(
        float(jnp.hypot(smooth["e_p"], smooth["e_q"])),
        float(classical[9]),
        rtol=2.0e-12,
        atol=2.0e-12,
    )
    np.testing.assert_allclose(float(smooth["cos_i"]), float(classical[10]), rtol=1e-12)
    np.testing.assert_allclose(float(smooth["Om_NE"]), float(classical[11]), rtol=1e-12)
    np.testing.assert_allclose(
        float(jnp.arctan2(smooth["e_q"], smooth["e_p"])),
        float(classical[12]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        float(smooth["lam"]),
        float(classical[12] + classical[13]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(float(reporting["e"]), float(classical[9]), rtol=1e-12)
    np.testing.assert_allclose(float(reporting["om"]), float(classical[12]), rtol=1e-12)
    np.testing.assert_allclose(float(reporting["nu"]), float(classical[13]), rtol=1e-12)


def test_galactic_term_applies_moasarc_adapter_once_before_provider():
    class PhysicalProvider:
        names = ("ML", "DL", "DS", "mu_N", "mu_E")

        def metadata(self):
            return {
                "mode": "conditional",
                "include_event_rate": False,
                "murel_interpolation": "bilinear",
                "sampled_distance": True,
                "units": {
                    "ML": "Msun", "DL": "kpc", "DS": "kpc",
                    "mu_N": "mas/yr", "mu_E": "mas/yr",
                },
            }

        def log_density(self, values):
            return -0.5 * sum(values[name] ** 2 for name in self.names)

    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(0.01, -0.02))
    term = _GalacticPriorTerm(PhysicalProvider(), physical_adapter=adapter)
    values = _values()
    result = term.jax_log_density(values)

    assert np.isfinite(float(result))
    assert set(adapter.physical_output_names).issuperset({"ML", "DL", "DS", "mu_N", "mu_E"})
    assert set(term.required_parameters) == set(adapter.required_model_names)
    assert term.metadata()["physical_adapter"]["physical_mapper_owner"] == "moasarc"


def test_galactic_adapter_takes_config_from_orbit_adapter():
    config = moasarc.KeplerOrbitAdapterConfig(eccentricity_mode="uniform_e")
    orbit = moasarc.KeplerOrbitPhysicalAdapter(config=config)
    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(1.0, 2.0), orbit_adapter=orbit)
    assert adapter.config is config
    with pytest.raises(ValueError, match="either orbit_adapter or config"):
        moasarc.KeplerGalacticPhysicalAdapter(
            v_earth=(1.0, 2.0), orbit_adapter=orbit, config=config
        )
