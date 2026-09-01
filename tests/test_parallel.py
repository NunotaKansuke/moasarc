import os

import numpy as np
import pytest

import moasarc


def _build_gaussian_model():
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-5.0, 5.0))

    @model.likelihood
    def gaussian(x):
        return -0.5 * ((x - 1.25) / 0.5) ** 2

    return model


def _build_lcbinint_model():
    times = np.linspace(-0.3, 0.3, 51)
    data = moasarc.LightCurveData(
        times, np.linspace(100.0, 101.0, len(times)), np.ones(len(times)),
        name="parallel-test",
    )
    event = moasarc.Event("parallel-test").add(data)
    model = moasarc.Model(engine="lcbinint", event=event)
    model.param("t0", moasarc.Uniform(-0.1, 0.1))
    for name, value in {
        "tE": 1.0, "u0": 0.05, "alpha": 0.5, "s": 0.95, "q": 0.01, "rho": 0.01,
    }.items():
        model.fixed(name, value)
    model.likelihood("gaussian", flux="fit")
    return model


def _build_auto_model():
    times = np.linspace(-0.3, 0.3, 101)
    data = moasarc.LightCurveData(
        times, np.linspace(100.0, 101.0, len(times)), np.ones(len(times)),
        name="parallel-auto",
    )
    model = moasarc.Model(event=moasarc.Event("parallel-auto").add(data))
    model.param("t0", moasarc.Uniform(-0.05, 0.05))
    for name, value in {
        "tE": 1.0, "u0": 0.008, "alpha": 0.5, "s": 0.95, "q": 0.01, "rho": 0.01,
    }.items():
        model.fixed(name, value)
    model.likelihood("gaussian", flux="fit")
    return model


def _build_raising_model():
    model = moasarc.Model()
    model.param("x", moasarc.Uniform(-5.0, 5.0))

    @model.likelihood
    def poisoned(x):
        if x > 4.0:
            raise ValueError("poisoned row")
        return -0.5 * x * x

    return model


def test_process_pool_matches_serial_log_prob_batch_gaussian():
    serial = _build_gaussian_model()
    rows = [[value] for value in np.linspace(-4.0, 4.0, 7)]
    expected = serial.log_prob_batch(rows)

    pool = moasarc.ProcessPoolProblem(_build_gaussian_model, n_workers=4)
    try:
        actual = pool.log_prob_batch(rows)
    finally:
        pool.shutdown()

    assert actual == pytest.approx(expected)


def test_process_pool_matches_serial_log_prob_batch_lcbinint():
    pytest.importorskip("lcbinint")
    serial = _build_lcbinint_model()
    rows = [[value] for value in np.linspace(-0.08, 0.08, 6)]
    expected = serial.log_prob_batch(rows)

    pool = moasarc.ProcessPoolProblem(_build_lcbinint_model, n_workers=3)
    try:
        actual = pool.log_prob_batch(rows)
    finally:
        pool.shutdown()

    assert actual == pytest.approx(expected)


def test_process_pool_auto_uses_one_shared_router_pilot():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    rows = [[value] for value in (-0.04, -0.02, 0.0, 0.02, 0.04, 0.01, -0.01, 0.03)]
    expected = _build_auto_model().log_prob_batch(rows)
    pool = moasarc.ProcessPoolProblem(_build_auto_model, n_workers=4)
    try:
        actual = pool.log_prob_batch(rows)
    finally:
        pool.shutdown()
    assert actual == pytest.approx(expected, abs=1.0e-12)


def test_process_pool_auto_sampler_matches_serial_chain():
    pytest.importorskip("lcbinint")
    if "vbm" not in moasarc.available_engines():
        pytest.skip("native VBMicrolensing bridge is unavailable")
    sampler = moasarc.sample.EnsembleSampler(nwalkers=8, seed=9)
    serial = sampler.run(_build_auto_model(), nsteps=4)
    pool = moasarc.ProcessPoolProblem(_build_auto_model, n_workers=4).warmup()
    try:
        parallel = sampler.run(pool, nsteps=4)
    finally:
        pool.shutdown()
    np.testing.assert_allclose(parallel.get_chain(), serial.get_chain(), rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(parallel.get_log_prob(), serial.get_log_prob(), rtol=0.0, atol=1.0e-12)


def test_process_pool_metadata_matches_serial_model():
    serial = _build_gaussian_model()
    pool = moasarc.ProcessPoolProblem(_build_gaussian_model, n_workers=2)
    try:
        assert pool.n_params() == serial.n_params()
        assert pool.optimizer_bounds == pytest.approx(serial.optimizer_bounds)
        assert pool.param_names == serial.param_names
        assert pool.transforms == serial.transforms
    finally:
        pool.shutdown()


def test_process_pool_defaults_to_half_the_logical_cpu_count():
    pool = moasarc.ProcessPoolProblem(_build_gaussian_model)
    try:
        expected = max(1, (os.cpu_count() or 1) // 2)
        assert pool._n_workers == expected
    finally:
        pool.shutdown()


def test_process_pool_can_pin_one_cpu_per_worker():
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("CPU affinity is unavailable on this platform")
    pool = moasarc.ProcessPoolProblem(
        _build_gaussian_model, n_workers=2, worker_cpu_count=1
    ).warmup()
    try:
        assert pool._describe()["cpu_affinity"] is not None
        assert len(pool._describe()["cpu_affinity"]) == 1
        assert np.isfinite(pool.log_prob_batch([[0.0], [1.0]])).all()
    finally:
        pool.shutdown()


def test_process_pool_problem_runs_full_ensemble_sampler():
    pool = moasarc.ProcessPoolProblem(_build_gaussian_model, n_workers=2).warmup()
    try:
        chain = moasarc.sample.EnsembleSampler(nwalkers=8, seed=3).run(
            pool, nsteps=6, burnin=2
        )
    finally:
        pool.shutdown()

    assert chain.get_chain().shape == (6, 8, 1)
    assert 0.0 <= chain.acceptance_fraction <= 1.0


def test_process_pool_problem_exception_propagates():
    pool = moasarc.ProcessPoolProblem(_build_raising_model, n_workers=2)
    try:
        with pytest.raises(Exception):
            pool.log_prob_batch([[0.0], [5.0], [1.0]])
    finally:
        pool.shutdown()


def test_process_pool_problem_rejects_lambda_factory():
    with pytest.raises(TypeError):
        moasarc.ProcessPoolProblem(lambda: moasarc.Model(), n_workers=2)


def test_process_pool_problem_rejects_fork_context():
    with pytest.raises(ValueError, match="mp_context='spawn'"):
        moasarc.ProcessPoolProblem(_build_gaussian_model, n_workers=2, mp_context="fork")


def test_process_pool_problem_shutdown_stops_accepting_work():
    pool = moasarc.ProcessPoolProblem(_build_gaussian_model, n_workers=2)
    pool.log_prob_batch([[0.0], [1.0]])
    pool.shutdown()
    with pytest.raises(RuntimeError):
        pool.log_prob_batch([[0.0], [1.0]])
