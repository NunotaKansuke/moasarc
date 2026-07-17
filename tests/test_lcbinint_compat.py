"""Optional cross-repository contract test.

Run with both local build directories on PYTHONPATH. This test intentionally
uses only the public lcbinint model protocol consumed by moasarc.
"""

import math

import numpy as np
import pytest


def test_lcbinint_model_is_a_moasarc_problem():
    lcbinint = pytest.importorskip("lcbinint")
    moasarc = pytest.importorskip("moasarc")

    truth = {
        "t0": 8000.0,
        "tE": 20.0,
        "u0": 0.15,
        "s": 1.2,
        "q": 0.08,
        "alpha": 0.4,
    }
    times = np.array([7998.0, 7999.0, 8000.0, 8001.0, 8002.0])
    light_curve = lcbinint.lc.LightCurve()
    observed = 1000.0 * light_curve(times, truth) + 25.0
    data = lcbinint.obs.LightCurveData(
        times, observed, np.full(len(times), 20.0), name="tiny"
    )
    model = lcbinint.bayes.Model(light_curve=light_curve, data=data)
    model.param("t0", lcbinint.bayes.Uniform(7990.0, 8010.0))
    model.param("tE", lcbinint.bayes.LogUniform(1.0, 100.0))
    model.param("u0", lcbinint.bayes.Uniform(0.01, 1.0))
    model.param("s", lcbinint.bayes.Uniform(0.5, 2.0))
    model.param("q", lcbinint.bayes.LogUniform(1.0e-3, 0.5))
    model.param("alpha", lcbinint.bayes.Uniform(0.0, math.pi))
    model.likelihood("gaussian")

    sampler = moasarc.sample.EnsembleSampler(nwalkers=12, seed=9)
    state = sampler.init_state(model)
    sampler.step(model, state)
    chain = sampler.collect(model, state)

    assert chain.get_chain().shape == (1, 12, model.n_params())
    assert chain.param_names == model.param_names
    assert 0.0 <= chain.acceptance_fraction <= 1.0

