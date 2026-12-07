"""The natural (g1,g2,g3,lom_szs,log(lom_ar-1/2)) Kepler chart."""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

import moasarc

THETA = np.asarray((9488.0, np.log(20.0), 0.1, np.log(0.1), np.log(1.2), -1.0, 0.3))
THETA_STAR, PI_EN, PI_EE = 0.0048, 0.021, -0.034


def _config():
    return moasarc.KeplerOrbitAdapterConfig(
        ds_config=moasarc.DSRawConfig("logit", 0.1, 15.9), lom_reference_epoch=9488.0
    )


def _context():
    rho = moasarc.MB21333_RHO_MAX / (1.0 + np.exp(-THETA[5]))
    return {
        "t0": THETA[0], "tE": np.exp(THETA[1]), "u0": THETA[2], "rho": rho,
        "q": np.exp(THETA[3]), "s": np.exp(THETA[4]), "alpha": THETA[6],
        "theta_star": THETA_STAR, "piEN": PI_EN, "piEE": PI_EE,
    }


def _raw_points(n=40, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, 5))
    raw[:, 1:3] *= 3e-3
    return raw


def test_raw_chart_maps_into_one_mirror_half_with_matching_ds():
    config = _config()
    raw_adapter = moasarc.KeplerOrbitPhysicalAdapter(config=config)
    natural = moasarc.KeplerNaturalOrbitAdapter(config=config)
    for raw in _raw_points():
        state = raw_adapter.decode_raw(jnp.asarray(raw), jnp.asarray(THETA), THETA_STAR, PI_EN, PI_EE)
        n5 = np.concatenate((np.asarray(state.gamma), [state.lom_szs, state.lom_ar]))
        sign, _ = moasarc.kepler_natural_mirror(
            dict(zip(natural.physical_output_names, n5))
        )
        assert float(sign) == config.gamma3_branch
        ds = natural.distance_source(jnp.asarray(n5), jnp.asarray(THETA), THETA_STAR, PI_EN, PI_EE)
        np.testing.assert_allclose(float(ds), float(state.ds), rtol=1e-9)
        assert n5[4] > 0.5


def test_encode_decode_round_trip_and_log_ar_jacobian():
    natural = moasarc.KeplerNaturalOrbitAdapter(config=_config())
    raw_adapter = moasarc.KeplerOrbitPhysicalAdapter(config=_config())
    state = raw_adapter.decode_raw(jnp.asarray(_raw_points(1)[0]), jnp.asarray(THETA), THETA_STAR, PI_EN, PI_EE)
    values = {"g1": state.gamma[0], "g2": state.gamma[1], "g3": state.gamma[2],
              "lom_szs": state.lom_szs, "lom_ar": state.lom_ar}
    u = natural.encode(values)
    decoded, logdet = natural.decode(jnp.asarray(u), _context())
    for name in natural.physical_output_names:
        np.testing.assert_allclose(float(decoded[name]), float(values[name]), rtol=1e-12)
    np.testing.assert_allclose(float(logdet), np.log(float(state.lom_ar) - 0.5), rtol=1e-12)
    np.testing.assert_allclose(natural.encode(dict(zip(natural.sampler_coordinate_names, u))), u)


def test_ds_bound_is_a_hard_support_edge():
    natural = moasarc.KeplerNaturalOrbitAdapter(config=_config())
    # Very slow rates need a huge GM-equivalent scale -> DS outside (0.1, 15.9).
    _, logdet = natural.decode(jnp.asarray((1e-9, 1e-9, 1e-9, 0.0, 0.0)), _context())
    assert float(logdet) == -np.inf
    free = moasarc.KeplerNaturalOrbitAdapter(config=_config(), enforce_ds_bounds=False)
    _, logdet = free.decode(jnp.asarray((1e-9, 1e-9, 1e-9, 0.0, 0.0)), _context())
    assert np.isfinite(float(logdet))


def test_ds_soft_ceiling_adds_a_smooth_taper():
    config = _config()
    hard = moasarc.KeplerNaturalOrbitAdapter(config=config)
    soft = moasarc.KeplerNaturalOrbitAdapter(config=config, ds_soft_ceiling=(14.5, 0.1))
    raw_adapter = moasarc.KeplerOrbitPhysicalAdapter(config=config)
    for raw in _raw_points(6, seed=5):
        state = raw_adapter.decode_raw(jnp.asarray(raw), jnp.asarray(THETA), THETA_STAR, PI_EN, PI_EE)
        n5 = (*np.asarray(state.gamma), float(state.lom_szs), float(state.lom_ar))
        u = jnp.asarray((*n5[:4], np.log(n5[4] - 0.5)))
        _, lh = hard.decode(u, _context())
        _, ls = soft.decode(u, _context())
        expected = float(lh) + float(jax.nn.log_sigmoid((14.5 - float(state.ds)) / 0.1))
        np.testing.assert_allclose(float(ls), expected, rtol=1e-12)
    # the hard edge still applies beyond the ceiling
    _, logdet = soft.decode(jnp.asarray((1e-9, 1e-9, 1e-9, 0.0, 0.0)), _context())
    assert float(logdet) == -np.inf
    # gradient stays finite through the taper
    grad = jax.grad(lambda v: soft.decode(v, _context())[1])(u)
    assert np.all(np.isfinite(np.asarray(grad)))


def test_galactic_density_is_mirror_symmetric():
    config = _config()
    raw_adapter = moasarc.KeplerOrbitPhysicalAdapter(config=config)
    galactic = moasarc.KeplerGalacticPhysicalAdapter(v_earth=(1.0, -2.0), config=config)
    ctx = _context()
    for raw in _raw_points(8, seed=3):
        state = raw_adapter.decode_raw(jnp.asarray(raw), jnp.asarray(THETA), THETA_STAR, PI_EN, PI_EE)
        values = dict(ctx, g1=state.gamma[0], g2=state.gamma[1], g3=state.gamma[2],
                      lom_szs=state.lom_szs, lom_ar=state.lom_ar)
        out, logdet = galactic.decode_values(values)
        _, mirrored = moasarc.kepler_natural_mirror(values)
        out_m, logdet_m = galactic.decode_values(mirrored)
        np.testing.assert_allclose(float(logdet_m), float(logdet), rtol=1e-9)
        for name in ("ML", "DL", "DS", "mu_N", "mu_E", "orbital_radi", "cos_i"):
            np.testing.assert_allclose(float(out_m[name]), float(out[name]), rtol=1e-9)
        np.testing.assert_allclose(
            float(out_m["e_p"] ** 2 + out_m["e_q"] ** 2),
            float(out["e_p"] ** 2 + out["e_q"] ** 2), rtol=1e-9,
        )
