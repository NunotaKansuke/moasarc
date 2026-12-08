import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

import moasarc
from moasarc.galactic import _GalacticPriorTerm


def _values(**update):
    values = {
        "t0": 8000.0, "tE": 30.0, "u0": 0.02, "rho": 0.001, "q": 0.01,
        "s": 0.9, "alpha": 0.5, "piEN": 0.1, "piEE": 0.2,
        "g1": 0.01, "g2": 0.02, "g3": 0.03, "lom_szs": 0.1, "lom_ar": 1.2,
        "theta_star": 0.001,
    }
    values.update(update)
    return values


def _random_states(count, seed=1):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield _values(
            g1=rng.normal(0.0, 0.03), g2=rng.normal(0.0, 0.03),
            g3=rng.normal(0.0, 0.03), lom_szs=rng.normal(0.0, 0.8),
            lom_ar=0.5 + rng.lognormal(0.0, 0.7),
        )


def _trig_weight(e, nu, mode, core):
    # Reference: dM/dnu with explicit (e, nu); uniform e as e/sqrt(e^2+core^2)
    # against the thermal 2e of the flat (e_p, e_q) chart.
    out = 1.5 * np.log1p(-e * e) - 2.0 * np.log1p(e * np.cos(nu))
    if mode == "time-uniform":
        out -= 0.5 * np.log(e * e + core * core)
    return out


@pytest.mark.parametrize("mode", ["time-thermal", "time-uniform"])
def test_orbit_prior_matches_trig_form_on_adapter_elements(mode):
    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(0.01, -0.02))
    prior = moasarc.KeplerOrbitPrior(mode=mode, core=0.05)
    ours, reference = [], []
    for values in _random_states(200):
        physical, logdet = adapter.decode_values(values, safe=True)
        if not np.isfinite(float(logdet)):
            continue
        e_p, e_q = float(physical["e_p"]), float(physical["e_q"])
        e = np.hypot(e_p, e_q)
        if not e < 1.0:
            continue
        nu = float(physical["lam"]) - np.arctan2(e_q, e_p)
        ours.append(float(prior.log_density(values)))
        reference.append(_trig_weight(e, nu, mode, 0.05))
    assert len(ours) > 50
    np.testing.assert_allclose(ours, reference, rtol=1e-9, atol=1e-9)


def test_true_anomaly_mode_is_zero_and_options_are_validated():
    prior = moasarc.KeplerOrbitPrior(mode="true-anomaly")
    assert float(prior.log_density(_values())) == 0.0
    with pytest.raises(ValueError):
        moasarc.KeplerOrbitPrior(mode="thermal")
    with pytest.raises(ValueError):
        moasarc.KeplerOrbitPrior(core=0.0)


def _circular(eps):
    # g perpendicular to r=(1,0,z) and |g|^2 (1+z^2) = (1,0,z)x g |^2 with
    # ar=1 is the circular orbit; eps tilts g radially to open e ~ eps.
    z = 0.3
    return _values(g1=-z * 0.02 + eps, g2=0.015, g3=0.02, lom_szs=z, lom_ar=1.0)


def test_time_uniform_is_smooth_through_the_circular_orbit():
    prior = moasarc.KeplerOrbitPrior(mode="time-uniform", core=0.05)
    names = ("g1", "g2", "g3", "lom_szs", "lom_ar")

    def logp(eps):
        values = _circular(eps)
        return prior.log_density({k: values[k] for k in names})

    grad = jax.grad(logp)
    hess = jax.grad(grad)
    eps = jnp.linspace(-2e-3, 2e-3, 41)
    values = jnp.asarray([logp(x) for x in eps])
    grads = jnp.asarray([grad(x) for x in eps])
    assert np.all(np.isfinite(values)) and np.all(np.isfinite(grads))
    # No cusp: the gradient is continuous through eps=0 and the curvature at
    # the circular orbit is finite.
    assert np.isfinite(float(hess(0.0)))
    assert np.max(np.abs(np.diff(np.asarray(grads)))) < 0.2 * np.max(np.abs(grads)) + 1e-9


def test_galactic_term_adds_orbit_prior():
    adapter = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(0.01, -0.02))

    class _Flat:
        names = ("ML", "DL", "DS", "mu_N", "mu_E")

        def log_density(self, values):
            return jnp.zeros(())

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

    prior = moasarc.KeplerOrbitPrior(mode="time-uniform")
    base = _GalacticPriorTerm(_Flat(), physical_adapter=adapter)
    term = _GalacticPriorTerm(_Flat(), physical_adapter=adapter, orbit_prior=prior)
    values = _values()
    difference = float(term.log_density(values)) - float(base.log_density(values))
    assert difference == pytest.approx(float(prior.log_density(values)), rel=1e-12)
    assert term.metadata()["orbit_prior"]["mode"] == "time-uniform"
