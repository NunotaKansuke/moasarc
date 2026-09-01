# moasarc architecture

## Dependency rule

moasarc owns the public observation model, coordinates, microlensing physical
modes, posterior composition, and inference algorithms. It does not implement
a Galactic population model. Numerical magnification is behind a private
built-in adapter and is never represented by backend objects in the public API.

```text
sampler / optimizer
        |
        v
 moasarc.Model (Problem)
   |       |       |
   v       v       v
prior   likelihood  physical provider
          |              |
          v              v
  auto router          gapmoe
  (lcbinint / VBM)
```

User code normally omits `engine` and receives `engine="auto"`; fixed
`"lcbinint"` and `"vbm"` modes are available for reproducibility.
`Event`, `LightCurveData`, `SkyCoord`, `Site`, `LimbDarkening`, and
`Microlensing` are all moasarc types. The adapter translates them into the
backend's internal representation, including dataset-specific sites.

## Coordinates and probability measure

`Model.param(name, prior, transform=...)` defines a prior in physical space and
a coordinate used by optimizers and samplers. A transform maps
optimizer → physical through `inverse()` and supplies
`log_abs_det_jacobian()`. Therefore every posterior evaluation uses

```text
log p(theta_optimizer)
  = log p(theta_physical)
  + log |d theta_physical / d theta_optimizer|.
```

`LogUniform` selects log optimizer coordinates by default. Custom prior objects
only need `bounds()` and `log_prob()`; old lcbinint `LogUniform` objects are
recognized without importing lcbinint.

Local `model.reparam(targets)` blocks replace physical target parameters with
new sampling parameters. Their transform returns a mapping of physical values,
and an optional explicit Jacobian is additive.

## Posterior components

`Model` evaluates components by numeric priority after parameter priors and
guards. A component can expose:

- `evaluate(values, context=None)` or `log_likelihood(values)`;
- optionally `evaluate_batch(values, contexts=None)` or
  `log_likelihood_batch(values)`.

`EvaluationContext` carries artifacts such as fitted flux, marginalized-flux
conditionals, and residuals without placing backend-specific fields in the
core `Problem` contract.

Guards run before every component. They are the correct place to reject unsafe
geometry before invoking an expensive magnification or Galactic engine.

## Magnification engines

The primary construction API is:

```python
model = Model(
    event=event,
    physics=Microlensing(parallax=True, t_ref=8000.0),
)
```

Physical coefficients such as `piEN`, `piEE`, `g1..g3`, and xallarap values
are normal sampled/fixed Model parameters. Mode selection lives in
`Microlensing`; event sky and dataset sites live in the observation objects.

`Numerics` is the single public numerical configuration object. Its `tol` and
`reltol` are canonical absolute/relative magnification targets and map to
lcbinint's finite-source tolerances and VBM's `Tol`/`RelTol`. Flat remaining
fields (`source_bins`, `caustic_bins`, `inverse_ray_grid`, and related
finite-source controls) tune lcbinint only when it is selected. Engines ignore
controls that are not meaningful to them; no backend option object is exposed
in the public API.

The private lcbinint adapter provides

```python
magnification_batch(times, parameter_mappings) -> array[nposition, ntime]
```

and `light_curve_log_likelihood_batch()`. The latter retains only one reusable
epoch row and fuses magnification, flux solving, and likelihood.

For a static binary finite source, `auto` runs the moasarc native router's
calibrated rule only on the first parameter position for a dataset/time grid.
The rule selects VBM when `Apoint < 1000`, excluding the poorly conditioned
boundary `0.95 < dcaustic/rho < 1.05`. If at least half the first curve selects
VBM, that epoch mask is frozen: subsequent rows use forced VBM on selected
epochs and lcbinint on the initially dangerous epochs. Otherwise the entire
dataset locks to lcbinint. This deliberately trades rare mask changes across
parameter space for lower optimizer/sampler hot-loop overhead.

Point-source, binary-source, triple-lens, parallax, and orbital-motion curves
remain on their configured lcbinint object in `auto`. Selected static-binary
points are evaluated by a symbol-hidden native VBM runtime
owned by moasarc; the router obtains only the trajectory-resolved geometry
from lcbinint's public C ABI. The VBM context is mutex-protected because it
owns reusable solver scratch. Invalid results still fall back to lcbinint at
the same point.

The engine boundary is deliberately below light-curve physics.  The shared
layer constructs trajectories (including parallax, orbital motion, and
xallarap), applies source-specific geometry, and composes binary-source flux
ratios. Forced `engine="vbm"` asks the configured lcbinint `LightCurve` for
root-solve-free geometry, preserving its sky and ground/space site, then
presents VBM with contiguous canonical arrays of
`(s, q, x, y, rho, limb-darkening, tolerance)`.  A fixed `engine="vbm"` curve
uses VBM for a whole parameter-row; `engine="lcbinint"`
uses the native contour implementation.  Thus choosing an engine changes the
finite-source integration method, not the source model, high-order effects,
flux model, or sampler path. Static sticky `auto` retains its cached mixed
epoch mask and uses scalar fallback only where that mask requires it.

Trajectory construction remains entirely on the lcbinint side before routing.
Therefore parallax, terrestrial/space sites, orbital motion, xallarap, and
dataset limb darkening are identical whichever integrator receives the final
source position.

## gapmoe protocol

`Model.galactic_prior()` consumes a provider with:

- `names` and `log_density(theta, context=..., magnitudes=...)`;
- optional `log_density_batch`, `is_valid`, and `sample_physical`.

With fixed context and magnitudes, ensemble proposals go through
`log_density_batch`, matching gapmoe's optimized QMC/JAX axis. A callable
context may use the current physical parameters and `EvaluationContext`; these
terms automatically run after light-curve likelihood evaluation when their
context depends on fitted flux.

## Sampler independence

`Model` itself implements `n_params()`, `optimizer_bounds`, `log_prob()`, and
`log_prob_batch()`. The bundled C++ Differential Evolution and stretch-move
sampler consume that protocol, while external samplers can call the same model
directly. New samplers should depend on `Problem`, never on `Model` internals.

## Next acceleration work

Implemented hot paths:

- flux solving and Gaussian/Student-t likelihood run in a GIL-free C++ batch;
- the moasarc native router calibrates once, then performs only cached-mask
  dispatch in later rows;
- `engine="lcbinint"` can select its fused GIL-free likelihood path; router
  modes use moasarc's GIL-free likelihood kernel after magnification;
- parameter rows are evaluated serially because the complete lcbinint root
  stack still contains shared scratch; this preserves scalar semantics under
  every `OMP_NUM_THREADS` setting. VBM calls are also serialized by its context
  mutex. The native batch still removes Python dispatch and intermediate data;
- `NativeMagnificationJaxBridge` transfers native arrays into JAX through
  DLPack without an intermediate host copy;
- `EnsembleSampler.run_to_backend()` streams bounded native history chunks
  directly into `HDF5Backend` and does not retain the full chain in memory;
- `@model.theta_star` builds a deterministic Sobol flux/theta-star quadrature,
  then fuses walker and quadrature axes around gapmoe with `jax.jit`/`jax.vmap`;
- `JaxProblem` offers a zero-dictionary, fully compiled posterior boundary;
- tau/ESS use a native radix-2 FFT;
- gapmoe conditional physical draws use compiled chunks and persist in HDF5;
- `ProcessPoolProblem` (`python/moasarc/parallel.py`) splits `log_prob_batch`
  across a persistent pool of worker processes, each building an independent
  `Model` (own engine, own VBM/lcbinint state) via a picklable factory
  function. This is deliberately process-based rather than thread-based:
  the note above about lcbinint's shared root-solver scratch (and moasarc's
  own VBM bridge sharing one mutable `VBMicrolensing` solver instance per
  engine) means concurrent *threads* in one process are not safe today.
  Separate processes have separate address spaces, so no such reentrancy
  proof is needed for `ProcessPoolProblem` to be correct. It requires no
  changes to `Problem`/the C++ sampler — any object implementing
  `log_prob_batch()` composes directly with `EnsembleSampler`/
  `DifferentialEvolution`.
  Its start method is fixed to `spawn`. When an `auto` engine is present, the
  first batch is shared as a canonical calibration sequence: each worker
  evaluates it before its own first task, so all router contexts freeze an
  identical mask and parallel sampling remains independent of chunk routing.

On the development CPU, `benchmarks/benchmark_hotpaths.py` currently measures
the C++ 64 × 1000 flux-likelihood kernel at roughly 0.17 ms, about 10× faster
than the NumPy per-position reference. These are local indicative numbers, not
a cross-platform performance guarantee.

The JAX/XLA boundary is intentionally outside magnification. The current DLPack
bridge feeds native results into the compiled gapmoe/theta-star stage; a custom
XLA call is not required for the present CPU engines.
