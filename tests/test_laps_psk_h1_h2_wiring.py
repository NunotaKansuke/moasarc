"""P3-2: PSK reparam block wiring compatibility with H1 (explicit DS) and H2
(explicit theta*).

``add_psk_orbit_block``'s transform only ever sees its own block-local
sampled values (moasarc.Model._decode's ``local`` dict is built strictly
from ``block.parameters`` -- see ``model.py``); an explicit-DS coordinate
registered as an ordinary top-level ``model.param("DS", ...)`` (H1's
existing pattern, ``test_laps_gapmoe_ds_sample.py``) is therefore invisible
to the PSK block's ``context`` callable unless it (and anything else the
context computation needs: ``rho, piEN, piEE``) is *also* registered on the
same block, as an identity-passthrough target -- add it as a block-local
``.param()`` and list it among ``targets`` beyond the first 5; the
transform forwards it through unchanged.

This test demonstrates that pattern end-to-end, reusing the exact
``_lc_to_phys_kepler``-style physical relation (``thE=thS/rho,
ML=thE/(KAPPA*piE), DL=1/(thE*piE+1/DS), RE=DL*thE``) against the Roman
fast fixture's truth numbers from ``.note/PSK_conventions.md`` section 6
(thS=0.000252352244 mas, rho=0.0018, piEN=0.12, piEE=-0.08,
DS=8.989300009 kpc -> ML=0.119377889587 Msun, RE=1.066429607 AU) -- the
same anchor P3-1's smoke test uses, so a match here confirms the
passthrough context sees exactly the values it should.

The second test is an H2 smoke test: an explicit ``theta_star`` term
(``mode="explicit"``) coexists with the PSK orbital reparam block on the
same Model without interference (it only ever touches
``context["thS"]``, never the orbital names).
"""

import math

import numpy as np
import pytest

import moasarc

gapmoe_orbit = pytest.importorskip(
    "gapmoe.orbit.projected_kepler",
    reason="requires gapmoe branch laps-orbit-proposal on PYTHONPATH",
)

from moasarc.laps.psk import add_psk_orbit_block  # noqa: E402

_KAPPA = 8.1429  # mas / Msun, matches gapmoe.param_types.binary_lens._KAPPA

# Roman fast fixture truth (.note/PSK_conventions.md section 6).
_THS = 0.000252352244  # mas
_RHO = 0.0018
_PIEN = 0.12
_PIEE = -0.08
_DS = 8.989300009  # kpc

_PSK_TRUTH = dict(
    log_s=0.198850858745,
    h=-0.177639449,
    k=-0.493175402,
    cos_i=-0.00121290856386,
    mean_longitude=-2.873162712,
)
_EXPECTED = dict(
    g1=7.030743672e-06,
    g2=-4.999275539e-06,
    g3=-4.119826095e-03,
    lom_szs=0.26962203,
    lom_ar=1.1061229,
)


def _orbital_context_from_passthrough(local, gapmoe_orbit=gapmoe_orbit):
    """H1 explicit-DS: total_mass/R_E from (rho, piEN, piEE, DS) passthrough.

    Mirrors gapmoe.param_types.binary_lens._lc_to_phys_kepler's
    thE/ML/DL/RE relations, but with DS taken as an explicit input instead
    of solved from the orbital vis-viva equation (the H1 case: no gapmoe
    Kepler+explicit-DS param_type exists yet, so this closure stands in for
    it for wiring-compatibility purposes).
    """
    thE = _THS / local["rho"]
    piE = math.sqrt(local["piEN"] ** 2 + local["piEE"] ** 2)
    total_mass = thE / (_KAPPA * piE)
    pi_rel = thE * piE
    pi_S = 1.0 / local["DS"]
    DL = 1.0 / (pi_rel + pi_S)
    einstein_radius_physical = DL * thE
    return gapmoe_orbit.OrbitalContext(
        total_mass=total_mass,
        einstein_radius_physical=einstein_radius_physical,
        proper_motion_pa=None,
        reference_epoch=0.0,
    )


def test_psk_block_supports_explicit_ds_passthrough_for_einstein_radius():
    model = moasarc.Model()
    targets = ("g1", "g2", "g3", "lom_szs", "lom_ar", "rho", "piEN", "piEE", "DS")
    block = add_psk_orbit_block(
        model, context=_orbital_context_from_passthrough, targets=targets
    )
    block.param("rho", moasarc.Uniform(1.0e-4, 1.0e-1))
    block.param("piEN", moasarc.Uniform(-1.0, 1.0))
    block.param("piEE", moasarc.Uniform(-1.0, 1.0))
    block.param("DS", moasarc.Uniform(1.0, 20.0))  # kpc

    assert set(model.param_names) == {
        "log_s", "h", "k", "cos_i", "mean_longitude", "rho", "piEN", "piEE", "DS",
    }

    theta = [
        _PSK_TRUTH[name] if name in _PSK_TRUTH else
        {"rho": _RHO, "piEN": _PIEN, "piEE": _PIEE, "DS": _DS}[name]
        for name in model.param_names
    ]
    values = model.physical_values(theta)

    for name, expected in _EXPECTED.items():
        assert values[name] == pytest.approx(expected, abs=1.0e-8)
    # Passthrough coordinates land in values unchanged.
    assert values["rho"] == pytest.approx(_RHO)
    assert values["piEN"] == pytest.approx(_PIEN)
    assert values["piEE"] == pytest.approx(_PIEE)
    assert values["DS"] == pytest.approx(_DS)


def _linear_curve(times, values):
    # Depends only on the non-orbital "slope" parameter; ignores the PSK
    # reparam block's targets entirely (g1, g2, g3, lom_szs, lom_ar), the
    # same way any real orbital-motion light-curve engine would consume
    # them -- this stand-in only needs *some* non-degenerate array to route
    # flux artifacts through the theta_star machinery.
    return 1.0 + values["slope"] * np.asarray(times, dtype=float)


def test_explicit_theta_star_coexists_with_psk_orbit_block():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    time = np.linspace(-1.0, 1.0, 8)
    flux = 100.0 * _linear_curve(time, {"slope": 0.2}) + 5.0
    data = moasarc.Dataset(time, flux, np.full_like(time, 2.0), "d")

    model = moasarc.Model(light_curve=_linear_curve, data=data)
    fixed_context = gapmoe_orbit.OrbitalContext(
        total_mass=0.119377889587,
        einstein_radius_physical=1.066429607,
        proper_motion_pa=None,
        reference_epoch=0.0,
    )
    add_psk_orbit_block(model, context=fixed_context)

    model.param("slope", moasarc.Uniform(-1.0, 1.0))
    model.param("log_thetaS", moasarc.Flat(math.log(1.0e-5), math.log(1.0e-1)))
    model.likelihood("gaussian", flux="fit")

    @model.theta_star(mode="explicit", param="log_thetaS")
    def relation(fluxes):
        return jnp.log(fluxes["d"]["Fs"] * 1.0e-3), jnp.asarray(0.1)

    class _DummyGalaxy:
        names = ("g1",)

        def log_density(self, theta, *, context):
            del theta
            thS = context["thS"]
            return -0.5 * (jnp.log(thS) - math.log(1.0e-3)) ** 2

    model.galactic_prior(_DummyGalaxy(), context={})

    # Top-level model.param()s always precede reparam-block locals in
    # Model._layout() (see model.py), regardless of registration order.
    assert model.param_names == [
        "slope", "log_thetaS", "log_s", "h", "k", "cos_i", "mean_longitude",
    ]
    theta = [
        0.2, math.log(1.0e-3), _PSK_TRUTH["log_s"], _PSK_TRUTH["h"],
        _PSK_TRUTH["k"], _PSK_TRUTH["cos_i"], _PSK_TRUTH["mean_longitude"],
    ]
    total = model.log_prob(theta)
    assert math.isfinite(total)

    values = model.physical_values(theta)
    for name, expected in _EXPECTED.items():
        assert values[name] == pytest.approx(expected, abs=1.0e-8)
