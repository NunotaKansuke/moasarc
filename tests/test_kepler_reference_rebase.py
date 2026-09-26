from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

import moasarc
from moasarc._geometry import PreparedGeometry
from moasarc._orbits import kepler_orbital_motion


jax.config.update("jax_enable_x64", True)


_STATE = {
    "separation": 0.5303731749904,
    "angle": -1.6200477669807274,
    "w1": -0.0033677434080204363,
    "w2": 0.0029291055462716702,
    "w3": -0.0020141954715049435,
    "line_of_sight_ratio": -1.6717801515067165,
    "semimajor_axis_ratio": 1.0000685082938785,
}


def _orbit_values(state, reference):
    return kepler_orbital_motion(
        jnp.asarray(reference),
        *[jnp.asarray(state[name]) for name in (
            "separation",
            "angle",
            "w1",
            "w2",
            "w3",
            "line_of_sight_ratio",
            "semimajor_axis_ratio",
        )],
        jnp.asarray(reference),
    )


def test_near_circular_state_is_not_collapsed_to_the_circular_pivot():
    state = _orbit_values(_STATE, 8000.972596703816)
    np.testing.assert_allclose(
        state.separation, _STATE["separation"], rtol=0.0, atol=2.0e-10
    )
    np.testing.assert_allclose(
        np.sin(state.angle), np.sin(_STATE["angle"]), rtol=0.0, atol=2.0e-10
    )
    np.testing.assert_allclose(
        np.cos(state.angle), np.cos(_STATE["angle"]), rtol=0.0, atol=2.0e-10
    )


def test_rebase_preserves_the_absolute_kepler_trajectory():
    old_epoch = 8000.972596703816
    new_epoch = 8001.372596703816
    rebased = moasarc.rebase_kepler_reference(
        *[_STATE[name] for name in (
            "separation",
            "angle",
            "w1",
            "w2",
            "w3",
            "line_of_sight_ratio",
            "semimajor_axis_ratio",
        )],
        old_epoch,
        new_epoch,
    )
    times = jnp.asarray(
        (old_epoch - 4200.0, old_epoch, old_epoch + 4200.0),
        dtype=jnp.float64,
    )
    old = kepler_orbital_motion(
        times,
        *[jnp.asarray(_STATE[name]) for name in (
            "separation",
            "angle",
            "w1",
            "w2",
            "w3",
            "line_of_sight_ratio",
            "semimajor_axis_ratio",
        )],
        old_epoch,
    )
    new = kepler_orbital_motion(
        times,
        *rebased,
        new_epoch,
    )
    np.testing.assert_allclose(new.separation, old.separation, rtol=0.0, atol=2.0e-8)
    np.testing.assert_allclose(
        np.sin(new.angle), np.sin(old.angle), rtol=0.0, atol=2.0e-8
    )
    np.testing.assert_allclose(
        np.cos(new.angle), np.cos(old.angle), rtol=0.0, atol=2.0e-8
    )
    np.testing.assert_allclose(
        new.line_of_sight_separation,
        old.line_of_sight_separation,
        rtol=0.0,
        atol=2.0e-8,
    )


def test_parallax_and_kepler_rebases_preserve_the_current_geometry_contract():
    """Changing both legacy reference epochs must not rotate the light curve."""

    old_epoch = 9500.0
    new_epoch = 9500.2
    ra_deg, dec_deg = 267.0, -34.0
    base = {
        "t0": old_epoch,
        "tE": 25.0,
        "u0": 0.1,
        "alpha": 0.7,
        "s": 0.9,
        "q": 0.03,
        "rho": 0.002,
        "piEN": 0.6,
        "piEE": -0.3,
        "g1": 0.002,
        "g2": 0.004,
        "g3": -0.001,
        "lom_szs": 0.3,
        "lom_ar": 1.2,
    }
    times = np.linspace(old_epoch - 1000.0, old_epoch + 1000.0, 101)
    old_model = moasarc.MicrolensModel(
        parallax=True, orbital_motion="kepler", t_ref=old_epoch
    )
    new_model = moasarc.MicrolensModel(
        parallax=True, orbital_motion="kepler", t_ref=new_epoch
    )
    sky = moasarc.SkyCoord(ra_deg, dec_deg)
    old_geometry = PreparedGeometry(old_model, times=times, sky=sky)
    new_geometry = PreparedGeometry(new_model, times=times, sky=sky)
    old_result = old_geometry.evaluate(
        jnp.asarray(times), *old_geometry.pack(base)
    )

    parallax = moasarc.rebase_parallax_reference(
        base["t0"],
        base["tE"],
        base["u0"],
        base["alpha"],
        base["piEN"],
        base["piEE"],
        old_epoch,
        new_epoch,
        ra_deg,
        dec_deg,
    )
    orbit = moasarc.rebase_kepler_reference(
        base["s"],
        base["alpha"],
        base["g1"],
        base["g2"],
        base["g3"],
        base["lom_szs"],
        base["lom_ar"],
        old_epoch,
        new_epoch,
    )
    rebased = dict(base)
    rebased.update(
        t0=parallax.t0,
        tE=parallax.tE,
        u0=parallax.u0,
        piEN=parallax.piEN,
        piEE=parallax.piEE,
        s=orbit.separation,
        alpha=orbit.angle - parallax.frame_rotation,
        g1=orbit.w1,
        g2=orbit.w2,
        g3=orbit.w3,
        lom_szs=orbit.line_of_sight_ratio,
        lom_ar=orbit.semimajor_axis_ratio,
    )
    new_result = new_geometry.evaluate(
        jnp.asarray(times), *new_geometry.pack(rebased)
    )

    for index in (0, 1, 4):
        np.testing.assert_allclose(
            np.asarray(new_result[index]),
            np.asarray(old_result[index]),
            rtol=0.0,
            atol=1.0e-9,
        )
