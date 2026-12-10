from __future__ import annotations

import moasarc


def test_nuts_progress_log_is_line_flushed_and_teeed(tmp_path):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    progress_log = tmp_path / "nested" / "nuts.log"
    result = model.nuts(
        init_param={"x": 1.0},
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        progress_bar=False,
        progress_log_path=progress_log,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )

    assert result.diagnostics["potential_evaluation"] == "callback"
    assert "[moasarc] role=production" in progress_log.read_text()


def test_nuts_iteration_log_records_parameters_and_acceptance(tmp_path):
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    iteration_log = tmp_path / "nuts.iter"
    model.nuts(
        init_param={"x": 1.0},
        num_warmup=30,
        num_samples=5,
        num_chains=1,
        progress_bar=True,
        iteration_log_path=iteration_log,
        max_retries=0,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )

    lines = iteration_log.read_text().splitlines()
    assert lines[0].startswith("# it steps depth sat div eps accept")
    rows = [line for line in lines if line.startswith("it=")]
    assert len(rows) == 35
    assert all(" x=" in row and "eps=" in row and "accept=" in row for row in rows)
    assert any(line.startswith("# SUMMARY") for line in lines)


def _gaussian_model():
    model = moasarc.BayesModel(microlensing=moasarc.MicrolensModel())
    model.prior("x", moasarc.Normal(0.0, 1.0))

    @model.likelihood
    def likelihood(x):
        return -0.5 * ((x - 1.5) / 0.3) ** 2

    return model


def test_nuts_warns_when_jobs_exceeds_chain_count():
    import pytest

    with pytest.warns(UserWarning, match=r"jobs=4 exceeds num_chains=1") as caught:
        result = _gaussian_model().inference.nuts(
            init_param={"x": 1.0},
            num_warmup=10,
            num_samples=8,
            num_chains=1,
            jobs=4,
            output_dir=None,
            progress_bar=False,
        )

    assert len(caught) == 1
    assert result.diagnostics["jobs"] == 1
    assert result.samples["x"].shape == (1, 8)


def test_multichain_run_writes_log_checkpoint_and_metric(tmp_path):
    import numpy as np

    result = _gaussian_model().nuts(
        init_param={"x": 1.0},
        num_warmup=30,
        num_samples=20,
        num_chains=2,
        chain_method="sequential",
        output_dir=tmp_path,
        parameterization=moasarc.ParameterizationConfig(parallax="direct"),
    )
    rows = [
        line for line in (tmp_path / "production_iter.log").read_text().splitlines()
        if line.startswith("it=")
    ]
    assert len(rows) == 2 * 50
    assert {row.split("chain=")[1][0] for row in rows} == {"0", "1"}
    saved = np.load(tmp_path / "production_samples.npz")
    assert saved["x"].shape == (2, 20)
    assert saved["warmup_x"].shape == (2, 30)
    np.testing.assert_allclose(saved["x"], result.samples["x"])
    metric = np.load(tmp_path / "production_adaptation.npz")
    assert "inverse_mass_matrix" in metric and "step_size" in metric
    assert [attempt.role for attempt in result.attempts] == ["production"]


def test_independent_jobs_keep_draws_and_metrics_per_chain(tmp_path):
    import json
    import numpy as np

    options = dict(
        init_param={"x": 1.0}, initialization="manual",
        num_warmup=30, num_samples=6, num_chains=2, max_tree_depth=3,
        iteration_log_every=3, progress_bar=False, max_retries=0,
    )
    parallel = _gaussian_model().inference.nuts(
        **options, jobs=2, output_dir=tmp_path / "parallel",
    )
    serial = _gaussian_model().inference.nuts(**options, jobs=1, output_dir=None)
    np.testing.assert_array_equal(parallel.samples["x"], serial.samples["x"])
    assert parallel.diagnostics["chain_seeds"] == serial.diagnostics["chain_seeds"]
    assert parallel.diagnostics["jobs"] == 2
    role = tmp_path / "parallel" / "production"
    with np.load(role / "samples.npz") as saved:
        np.testing.assert_array_equal(saved["x"], parallel.samples["x"])
    for index in (1, 2):
        directory = role / f"chain_{index:02d}"
        rows = (directory / "production_iter.log").read_text().splitlines()
        assert sum(row.startswith("it=") for row in rows) == 12
        assert all(label in rows[-1] for label in (
            "mean_acc=", "acc=", "div_total=", "div=", "step_size=", "leapfrog=",
        ))
        rows = [json.loads(row) for row in
                (directory / "production_draws.jsonl").read_text().splitlines()]
        assert [row["iteration"] for row in rows] == list(range(1, 37))
        assert [row["phase"] for row in rows] == ["warmup"] * 30 + ["sample"] * 6
        metrics = sorted((directory / "production_metrics").glob("*.npz"))
        assert metrics[0].name == "iter_000000.npz" and len(metrics) > 1
        with np.load(metrics[-1]) as metric, np.load(directory / "production_adaptation.npz") as final:
            np.testing.assert_array_equal(metric["inverse_mass_matrix"], final["inverse_mass_matrix"])
            assert 0 < metric["iteration"] <= 30
