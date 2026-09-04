"""End-to-end smoke: PB24160 PRIME H/J through the HMC-first pipeline.

Marked ``slow`` -- it loads real photometry and runs a live (short) NUTS chain
including the parallax/Fisher pilots.  Opt in with ``pytest -m slow``.

Reference: hmc_repro events/PB24160 champion run
``PB24160_gapmoe_sampledflux_full_all30_dense_depth6_warmup1000_samples1000``.
Only the two IR datasets are used here (design doc section 9: PB24160 contributes
band-dependent limb darkening and the source-colour multiplicity, nothing else).
"""

import os

import numpy as np
import pytest

import moasarc

pytestmark = pytest.mark.slow

_DATA = os.environ.get(
    "PB24160_DATA", "/rogue1_8/nunota/hmc_repro/events/PB24160/data"
)

# Champion medians, summary/.../quantiles_16_50_84.csv (t in HJD - 2450000).
_CHAMPION = {
    "t0": 10578.3309,
    "tE": 178.0848,
    "u0": 0.0309175,
    "rho": 0.0041536,
    "q": 0.9938993,
    "s": 0.2321043,
    "alpha": 1.0184333,
}


def _load(name, thin=1):
    path = os.path.join(_DATA, f"{name}.dat.flux")
    if not os.path.exists(path):
        pytest.skip(f"PB24160 data not available: {path}")
    columns = np.loadtxt(path)[::thin]
    return moasarc.LightCurveData(
        columns[:, 0], columns[:, 1], columns[:, 2], name=name, band=name[-1]
    )


def _model():
    event = moasarc.Event("PB24160")
    # Thin the denser H series so the finite-source VBM smoke stays a smoke;
    # J is already small.  Peak coverage is preserved (uniform decimation).
    event.add(_load("PRIME_H", thin=4))
    event.add(_load("PRIME_J", thin=1))
    model = moasarc.BayesModel(event=event, engine="vbm")
    # Tight-but-real priors on the well-constrained kinematics; the finite-source
    # binary geometry is pinned to the champion so the smoke stays cheap.
    model.prior("t0", moasarc.Normal(_CHAMPION["t0"], 0.05))
    model.prior("tE", moasarc.Normal(_CHAMPION["tE"], 7.0))
    model.prior("u0", moasarc.Normal(_CHAMPION["u0"], 0.0015))
    for name in ("rho", "q", "s", "alpha"):
        model.fixed(name, _CHAMPION[name])
    model.photometry(reference="PRIME_H")
    model.likelihood("gaussian")
    return model


def test_pb24160_hj_nuts_smoke():
    model = _model()
    try:
        target = model.compile()
    except ModuleNotFoundError as error:
        pytest.skip(str(error))

    assert target.check_gradients().finite

    result = model.nuts(
        num_warmup=12,
        num_samples=12,
        num_chains=1,
        pilot_warmup=12,
        pilot_samples=12,
        max_tree_depth=5,
        progress_bar=False,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )

    roles = [attempt.role for attempt in result.attempts]
    assert "fisher-pilot" in roles
    for name in ("t0", "tE", "u0", "Fs_PRIME_H", "Fs_PRIME_J"):
        assert np.all(np.isfinite(result.samples[name]))
    assert result.diagnostics["divergence_fraction"] < 0.5
    # Starts at the champion t0 (prior mean); a healthy short chain stays local.
    assert abs(float(np.median(result.samples["t0"])) - _CHAMPION["t0"]) < 0.5
