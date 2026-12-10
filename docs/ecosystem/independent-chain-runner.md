# Independent chain runner

`moasarc.NUTS` supports NumPyro's `sequential`, `parallel`, and `vectorized`
chain methods.  Callback-backed native photometry can still benefit from
independent OS processes: each process owns its native target and one
sequential chain, so host callbacks do not serialize through one process.

moasarc provides the reusable outer runner for that case:

```python
import moasarc

config = moasarc.IndependentChainConfig(
    output_dir="runs/ob171630",
    workers=4,
    seed=230598,
    num_samples=2000,
    metadata={"num_warmup": 1000, "max_tree_depth": 10},
)

def command(worker):
    return [
        python_executable,
        "run_one_chain.py",
        "--seed", str(worker.seed),
        "--progress-log", str(worker.progress_log),
        "--output", str(worker.output),
    ]

result = moasarc.IndependentChainRunner(config, command).run()
```

The worker command remains caller-owned because model construction, data
loading, and environment-specific physical adapters are caller-specific.  It
must write each worker's NPZ shard with arrays shaped
`(1, num_samples, ...)`.  The runner provides:

- `worker_XX.progress.log` and `worker_XX.console.log`;
- a multiplexed `launcher.log`;
- a periodic `resource.log` with worker RSS and CPU usage;
- atomic `manifest.json`, `status.json`, and merged `samples.npz` artifacts;
- `resume=True`, which skips readable valid shards and merges them again.

The event repository may therefore only define the worker command.  It should
not duplicate process supervision or shard merging.

## Run NUTS from a model

```python
result = model.inference.nuts(
    num_chains=4,
    jobs=4,
    num_warmup=500,
    num_samples=500,
    output_dir="runs/event-fit",
)
```

Each job runs one chain in its own local Python process. `jobs=1` runs the
chains in order in the calling process. A value between 1 and `num_chains`
limits how many chains run at once. If `jobs` exceeds `num_chains`, NUTS
warns and uses at most one job per chain. The chains use the same seeds and
starting positions for a given configuration, regardless of `jobs`.
Each chain's progress shows the current and running mean acceptance
probabilities, the current divergence flag, cumulative warmup and sampling
divergences, the step size, and the number of leapfrog steps.

Outputs are grouped by attempt and chain. For example,
`production/chain_01/production_draws.jsonl` is appended as transitions finish.
Rows identify warmup and retained samples. The `production_metrics/` directory
holds the initial and updated inverse mass matrices with the corresponding
step sizes and iteration numbers. `production_adaptation.npz` records the
final adaptation, and `production/samples.npz` holds the combined retained
draws. Use a fresh output directory for each fit. Omit `output_dir` for an
automatically named run directory, or pass `None` for an in-memory fit.
`iteration_log_every` controls detailed log rows independently of sample saving.

The explicit `chain_method` option selects the NumPyro-style device execution
used by existing callers. For scheduler submission or custom worker environments,
use the command-based runner above.
