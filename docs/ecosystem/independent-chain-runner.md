# Independent chain runner

`moasarc.NUTS` supports NumPyro's `sequential`, `parallel`, and `vectorized`
chain methods.  Callback-backed native photometry can still benefit from
independent OS processes: each process owns its native target and one
sequential chain, so host callbacks do not serialize through one process.

MOASARC provides the reusable outer runner for that case:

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
