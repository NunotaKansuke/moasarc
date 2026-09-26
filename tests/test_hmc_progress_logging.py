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
