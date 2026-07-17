"""Optional cross-repository backend contract test."""

import numpy as np
import pytest


def test_light_curve_backend_is_sampled_through_generic_problem_protocol():
    lcbinint = pytest.importorskip("lcbinint")
    moasarc = pytest.importorskip("moasarc")

    times = np.array([-0.5, 0.0, 0.5])
    curve = lcbinint.LightCurve()
    fixed = {"tE": 1.0, "s": 1.2, "q": 0.1, "alpha": 0.2}
    observed = curve(times, t0=0.0, u0=0.1, **fixed)

    class LightCurveProblem:
        param_names = ["t0", "u0"]
        optimizer_bounds = [(-0.25, 0.25), (0.02, 0.4)]
        transforms = ["identity", "identity"]

        @staticmethod
        def n_params():
            return 2

        @staticmethod
        def log_prob(position):
            model = curve(times, t0=position[0], u0=position[1], **fixed)
            residual = (model - observed) / 0.02
            return -0.5 * float(residual @ residual)

    problem = LightCurveProblem()
    sampler = moasarc.sample.EnsembleSampler(nwalkers=12, seed=9)
    state = sampler.init_state(problem)
    sampler.step(problem, state)
    chain = sampler.collect(problem, state)

    assert chain.get_chain().shape == (1, 12, 2)
    assert chain.param_names == problem.param_names
    assert 0.0 <= chain.acceptance_fraction <= 1.0

