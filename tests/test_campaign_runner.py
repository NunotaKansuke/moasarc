from __future__ import annotations

import sys

import numpy as np

import moasarc


_WORKER_SCRIPT = r'''
import pathlib
import sys
import numpy as np

output = pathlib.Path(sys.argv[1])
index = int(sys.argv[2])
samples = int(sys.argv[3])
print(f"worker={index} samples={samples}", flush=True)
np.savez_compressed(
    output,
    theta=np.full((1, samples, 2), float(index)),
    scalar=np.full((1, samples), float(index + 10)),
)
'''


def _factory(worker):
    return [
        sys.executable,
        "-c",
        _WORKER_SCRIPT,
        str(worker.output),
        str(worker.index),
        "3",
    ]


def test_independent_chain_runner_merges_logs_and_resources(tmp_path):
    config = moasarc.IndependentChainConfig(
        output_dir=tmp_path / "campaign",
        workers=2,
        jobs=1,
        seed=100,
        num_samples=3,
        resource_interval=0.01,
        metadata={"test": "campaign-runner"},
    )
    result = moasarc.IndependentChainRunner(config, _factory).run()

    assert result.output.is_file()
    assert result.status.is_file()
    assert result.manifest.is_file()
    assert result.resource_log.is_file()
    assert result.merged_samples["theta"].shape == (2, 3, 2)
    np.testing.assert_array_equal(result.merged_samples["theta"][:, 0, 0], [0.0, 1.0])
    assert '"state": "complete"' in result.status.read_text()
    assert "campaign_start" in result.resource_log.read_text()
    assert "worker=0 samples=3" in (tmp_path / "campaign/worker_00.console.log").read_text()
    assert "worker=1 samples=3" in (tmp_path / "campaign/worker_01.console.log").read_text()
    manifest = (tmp_path / "campaign/manifest.json").read_text()
    assert "moasarc.IndependentChainRunner" in manifest
    assert "test" in manifest
    launcher = (tmp_path / "campaign/launcher.log").read_text()
    assert launcher.index("[worker 0] worker=0") < launcher.index("worker=1 pid=")


def test_independent_chain_runner_resumes_valid_shards(tmp_path):
    output_dir = tmp_path / "campaign"
    first = moasarc.IndependentChainRunner(
        moasarc.IndependentChainConfig(
            output_dir=output_dir,
            workers=2,
            seed=200,
            num_samples=3,
        ),
        _factory,
    ).run()

    resumed = moasarc.IndependentChainRunner(
        moasarc.IndependentChainConfig(
            output_dir=output_dir,
            workers=2,
            seed=200,
            num_samples=3,
            resume=True,
        ),
        _factory,
    ).run()

    np.testing.assert_array_equal(
        resumed.merged_samples["theta"], first.merged_samples["theta"]
    )
    status = (output_dir / "status.json").read_text()
    assert '"0": "resumed"' in status
    assert '"1": "resumed"' in status
