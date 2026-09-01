"""Full Kepler+parallax truth regression on the Roman planetary-caustic event."""

import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).parent / "data/roman_caustic_physical_gulls"
LIGHT_CURVE = ROOT / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc"
EPHEMERIS = ROOT.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv"
BANDS = ("F146", "F087", "F213")
LIMB_DARKENING = (0.358, 0.486, 0.273)


def _truth():
    state = json.loads((ROOT / "physical_truth.json").read_text(encoding="utf-8"))[
        "vbm_binary_light_curve_kepler"
    ]
    values = dict(zip(state["parameter_order"], state["values"]))
    return state, {
        "t0": values["t0_reduced_jd"], "u0": values["u0"],
        "tE": np.exp(values["log_tE_days"]), "alpha": values["alpha_rad"],
        "rho": np.exp(values["log_rho"]), "s": np.exp(values["log_s"]),
        "q": np.exp(values["log_q"]), "piEN": values["piEN"],
        "piEE": values["piEE"], "g1": values["w1_per_day"],
        "g2": values["w2_per_day"], "g3": values["w3_per_day"],
        "lom_szs": values["sz_over_s"], "lom_ar": values["a_over_r"],
    }


def _event(raw, selected=None):
    import moasarc

    ephemeris = np.loadtxt(EPHEMERIS, delimiter=",", comments="#")
    event = moasarc.Event(sky=moasarc.SkyCoord(267.34689, -29.910865))
    for observatory, (band, limb) in enumerate(zip(BANDS, LIMB_DARKENING)):
        mask = raw[:, 5] == observatory
        if selected is not None:
            mask &= selected
        event.add(moasarc.LightCurveData(
            raw[mask, 10] - 2450000.0, raw[mask, 1], raw[mask, 2], name=band,
            site=moasarc.Site("space", ephemeris),
            limb_darkening=moasarc.LimbDarkening.linear(limb),
        ))
    return event


def _model(event, truth, engine="lcbinint"):
    import moasarc
    from moasarc.priors import LogUniform, Uniform

    model = moasarc.Model(engine, event=event, physics=moasarc.Microlensing(
        parallax=True, orbital_motion="kepler", t_ref=truth["t0"],
    ))
    model.likelihood("gaussian", flux="fit")
    bounds = [
        ("t0", Uniform(truth["t0"] - .3, truth["t0"] + .3)),
        ("u0", Uniform(.02, .05)), ("tE", Uniform(22., 31.)),
        ("alpha", Uniform(-.10, .10)), ("rho", LogUniform(.0018, .0035)),
        ("s", LogUniform(.80, 1.05)), ("q", LogUniform(.0006, .0016)),
        ("piEN", Uniform(-.03, .18)), ("piEE", Uniform(-.15, .05)),
        ("g1", Uniform(.0002, .0015)), ("g2", Uniform(.0015, .0055)),
        ("g3", Uniform(-.0012, -.0003)), ("lom_szs", Uniform(.10, .60)),
        ("lom_ar", Uniform(.80, 1.15)),
    ]
    for name, prior in bounds:
        model.param(name, prior)
    return model


def _optimizer_truth_vector(truth):
    return [
        truth["t0"], truth["u0"], truth["tE"], truth["alpha"],
        np.log(truth["rho"]), np.log(truth["s"]), np.log(truth["q"]),
        truth["piEN"], truth["piEE"], truth["g1"], truth["g2"], truth["g3"],
        truth["lom_szs"], truth["lom_ar"],
    ]


@pytest.mark.parametrize("engine", ["vbm", "lcbinint"])
def test_truth_has_unit_chi2_on_all_three_roman_bands(engine):
    pytest.importorskip("lcbinint")
    raw = np.loadtxt(LIGHT_CURVE, comments="#")
    _, truth = _truth()
    model = _model(_event(raw), truth, engine=engine)
    residual = np.asarray(model.residuals(_optimizer_truth_vector(truth)))
    assert len(residual) == len(raw)
    assert 0.95 < residual @ residual / (len(residual) - 6) < 1.10
