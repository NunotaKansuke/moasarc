# Geometry bridge connection result

Implementation and tests are complete in the isolated local integration checkouts.
MOASARC owns event geometry and physical AD; native engines receive geometry only.
See [the design](../../docs/ecosystem/geometry-bridge.md), [manifest](manifest.json)
and [raw benchmark](benchmark.json).

## Verification

- MOASARC: 152 passed, 0 failed (60.92 s).
- LCBININT batch contract: 18 passed, 0 failed (3.25 s).
- Public two-band example: finite static posterior/gradient and higher-order
  predictions using VBM for I and LCBININT for the LD R dataset.
- Wheel: geometry modules and the unchanged packaged Earth-table hash verified.
- Native/owned annual, terrestrial, spacecraft and lens-orbit geometry checked
  independently. Physical AD through both engines checked at two FD steps.
- Exact cache enabled/disabled changed-input value/gradient sequences are
  bitwise identical in both measured engines. Representative native statuses
  are [0,0,0]. Null diagnostic errors mean unavailable, not exact zero error.

## Synchronized CPU timing

Host rogue1, Intel Xeon Gold 6530, JAX 0.6.2, float64,
OMP_NUM_THREADS=1; shared host, no exclusive CPU pinning.
40 measured repetitions follow the first invocation; reported values are medians.
Timing includes Python call/dispatch and synchronization, not just the C++ kernel.
Geometry uses annual plus ground-site parallax, a circular lens orbit and
circular-elements xallarap; full parameters and resolved per-engine plans are
in the JSON. The changing-input sequence is piEN=.11 through .15 (40 values).

| Workload | Median |
| --- | ---: |
| Prepared geometry, 1,000 epochs, packed device parameter vector | 0.087 ms |
| VBM value/gradient, 3 epochs, repeated input | 0.498 ms |
| VBM value/gradient, 3 epochs, changing piEN | 0.608 ms |
| LCBININT value/gradient, 3 epochs, exact cache disabled, repeated input | 34.988 ms |
| LCBININT value/gradient, 3 epochs, exact cache enabled, repeated input | 0.016 ms |
| LCBININT value/gradient, 3 epochs, changing piEN, cache enabled | 35.261 ms |
| LCBININT value/gradient, 3 epochs, changing piEN, cache disabled | 35.336 ms |

One-time observer preparation took 0.564 s;
the packed geometry's first invocation (including compilation) took
0.069 s. Exact-repeat timing excludes the
first solve that fills the cache. The JSON also retains cold compilation and
the many-small-argument geometry dispatch measurement; that is distinct from
the packed compiled-posterior workload.

The changing-input cached/uncached costs are similar in this small sequential
measurement; it is not a statistical claim of zero overhead. The dramatic
LCBININT repeat improvement applies only to exact-key hits within the bounded
cache. The current critical-event driver does not reuse approximate continuation
seeds. VBM is unaffected by the LCBININT cache toggle. These rows do not establish
a general engine ranking, HMC speedup or large-dataset throughput.

## Fixed counterexamples and limits

An initial unsafeguarded Newton Kepler solve failed at e=.999999 on the bounded
mean-anomaly grid (maximum equation residual about 9.0e6). Safeguarded iteration
and implicit AD replace it; the new residual gate is 2e-14, not a loosened
threshold. Circular xallarap bypasses that iterative solve entirely.
Zero circular rates and zero velocity-mode xallarap amplitude have regular AD.

A preliminary Hermite Earth-table implementation differed from the installed
C++ target by about 1.7e-7 in source coordinates over +/-30 days. The bridge now
preserves that target's linear interpolation convention; the independent
agreement gate remains 2e-12. Preparation does not depend on an engine's runtime
trajectory implementation or optional astronomy libraries.

Prepared parallax supports physical-parameter derivatives at fixed observed
times, not time/sky/ephemeris derivatives. True invalid orbital domains remain
invalid; finite magnification results are not replaced by NaN merely for failing
a numerical error budget. Binary/single-source batch execution is implemented;
other multiplicities and GP/Student-t are separate work. No new long HMC,
precision campaign, subagents, external push or original-branch merge occurred.
