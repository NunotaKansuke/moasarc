import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

import moasarc
from moasarc.galactic import _GalacticPriorTerm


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

