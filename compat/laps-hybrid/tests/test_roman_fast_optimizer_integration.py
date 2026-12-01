"""Full Kepler+parallax optimization regression on the fast Roman event."""

import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).parent / "data/roman_fast_binary_gulls"
LIGHT_CURVE = ROOT / "roman_fast_binary_candidate/roman_fast_binary_candidate_0_0_9007.det.lc"
EPHEMERIS = ROOT / "roman_l2_vbm_matched_ephemeris.csv"
BANDS = ("F146", "F087", "F213")
LIMB_DARKENING = (0.407200474, 0.511650621, 0.321603086)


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
    event = moasarc.Event(sky=moasarc.SkyCoord(267.3428728814, -29.9132437429))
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
        ("u0", Uniform(.018, .045)), ("tE", Uniform(26., 35.)),
        ("alpha", Uniform(.08, .20)), ("rho", LogUniform(.0012, .0025)),
        ("s", LogUniform(1.12, 1.32)), ("q", LogUniform(.0006, .0016)),
        ("piEN", Uniform(.02, .22)), ("piEE", Uniform(-.18, .04)),
        ("g1", Uniform(-.0015, .0015)), ("g2", Uniform(-.0015, .0015)),
        ("g3", Uniform(-.0060, -.0020)), ("lom_szs", Uniform(.10, .45)),
        ("lom_ar", Uniform(.90, 1.30)),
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
    assert 0.95 < residual @ residual / (len(residual) - 6) < 1.12


def test_lm_moves_all_fourteen_kepler_parameters_and_validates_on_full_season():
    pytest.importorskip("lcbinint")
    import moasarc

    if not hasattr(moasarc.optimize, "LevenbergMarquardt"):
        pytest.skip(
            "LevenbergMarquardt is not built on this branch (lcbinint-router "
            "work in the main checkout); truth-chi2 fixture tests above still run"
        )

    raw = np.loadtxt(LIGHT_CURVE, comments="#")
    day = raw[:, 10] - 2461447.0
    # Preserve every point across the finite-source feature, broad planetary
    # deviation, and primary peak, plus a uniform season skeleton and all
    # sparse colour-band epochs. Final validation below uses every epoch; this
    # subset only keeps finite-difference iterations fast.
    selected = (
        ((day > 202.5) & (day < 203.5))
        | ((day > 208.5) & (day < 211.0))
        | ((day > 214.0) & (day < 216.0))
        | (raw[:, 5] != 0)
    )
    selected[np.where(raw[:, 5] == 0)[0][::8]] = True
    _, truth = _truth()
    model = _model(_event(raw, selected), truth)
    center = np.asarray(_optimizer_truth_vector(truth))
    perturb = np.array([
        2e-4, 1e-5, -2e-3, 1e-5, 2e-5, -2e-5, 2e-5,
        -5e-5, 5e-5, 2e-7, -2e-7, 2e-7, 5e-5, -5e-5,
    ])
    initial = center + perturb
    initial_chi2 = np.sum(np.square(model.residuals(initial)))
    result = moasarc.optimize.LevenbergMarquardt(
        initial, max_iterations=90, tolerance=3e-6, diff_step=2e-4,
    ).maximize(model)
    fitted_chi2 = np.sum(np.square(model.residuals(result.position)))

    assert result.converged, result.message
    assert len(result.position) == 14
    assert fitted_chi2 < initial_chi2
    assert np.count_nonzero(np.abs(np.asarray(result.position) - initial) > 1e-8) == 14

    full = _model(_event(raw), truth)
    full_chi2 = np.sum(np.square(full.residuals(result.position)))
    assert full_chi2 / (len(raw) - 14 - 6) < 1.25, (
        result.position, initial_chi2, fitted_chi2, full_chi2
    )
