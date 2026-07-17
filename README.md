# moasarc

`moasarc` is the backend-neutral inference layer extracted from `lcbinint`.
It owns optimization and sampling algorithms; numerical magnification remains
the responsibility of `lcbinint` or another backend.

The stable integration boundary is `moasarc::Problem`:

- dimension and optimizer-space bounds
- scalar or batch log-probability evaluation
- optional parameter metadata and least-squares residuals

The Python binding accepts any object implementing `n_params()`,
`optimizer_bounds`, and `log_prob()`. A `log_prob_batch()` method is used when
available. This deliberately matches the existing `lcbinint.bayes.Model`
protocol so the compatibility layer can preserve the current public API.

## Build

```bash
cmake -S . -B build -DMOASARC_BUILD_PYTHON=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Dependency direction

```text
moasarc core  <-  lcbinint inference adapter  ->  lcbinint magnification
```

`moasarc` must never include an `lcbinint` header. Backend-specific fast paths
belong in adapters, while the generic callback path stays usable with any
numerical model.

