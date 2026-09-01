# moasarc

`moasarc` is the user-facing, backend-neutral microlensing inference library.
It owns observations, coordinates, physical-mode configuration, posterior
composition, optimization, sampling, and persistence. For binary lenses its
default native engine calibrates a dataset-owned route between lcbinint and
VBMicrolensing; neither backend object appears in user analysis code.

The stable integration boundary is `moasarc::Problem`:

- dimension and optimizer-space bounds
- scalar or batch log-probability evaluation
- optional parameter metadata and least-squares residuals

The Python binding accepts any object implementing `n_params()`,
`optimizer_bounds`, and `log_prob()`. A `log_prob_batch()` method is used when
available. Magnification backends are lazy implementation details and are not
required in user analysis code.

## Composable model API

`moasarc.Model` builds a posterior without exposing a magnification backend or
binding it to a Galactic model, optimizer, or sampler. Priors are defined in
physical space; the model owns optimizer coordinates and includes their
Jacobians.

```python
import moasarc

event = moasarc.Event(
    "MOA-2026-BLG-001",
    sky=moasarc.SkyCoord("17:57:00", "-29:00:00"),
)
event.add(moasarc.LightCurveData(
    time, flux, flux_err,
    name="MOA", band="MOA-Red", observatory="Mt John",
    site=moasarc.Site("ground", -43.99, 170.46),
    limb_darkening=moasarc.LimbDarkening.linear(0.4),
))

physics = moasarc.Microlensing(
    lens="binary",
    source="single",
    parallax=True,
    terrestrial=True,
    orbital_motion="static",
    t_ref=8000.0,
)

model = moasarc.Model(event=event, physics=physics)  # engine="auto" by default
model.param("t0", moasarc.Uniform(7900, 8100))
model.param("tE", moasarc.LogUniform(1, 1000))
model.param("u0", moasarc.Uniform(-1, 1))
model.fixed("s", 1.2)
model.fixed("q", 0.01)
model.param("piEN", moasarc.Uniform(-1, 1))
model.param("piEE", moasarc.Uniform(-1, 1))
model.likelihood("gaussian", flux="fit")

@model.guard
def safe(tE, **_):
    return tE > 0

@model.prior
def scientific_prior(u0, **_):
    return 0.0 if abs(u0) < 0.8 else -10.0

result = moasarc.optimize.DifferentialEvolution().maximize(model)
chain = moasarc.sample.EnsembleSampler(nwalkers=64).run(model, nsteps=1000)
```

For an informed optimizer-space start—such as a canonical VBMicrolensing
Kepler state—use a real local optimizer.  LM uses profiled photometric
residuals; Nelder--Mead, Powell, and Minuit optimize the posterior directly:

```python
lm = moasarc.optimize.LevenbergMarquardt(truth_theta).maximize(model)
powell = moasarc.optimize.Powell(truth_theta).maximize(model)
simplex = moasarc.optimize.NelderMead(truth_theta).maximize(model)
minuit = moasarc.optimize.Minuit(truth_theta).maximize(model)
# CMA-ES is useful as an intermediate correlated global search.
cmaes = moasarc.optimize.CMAES(truth_theta, sigma=0.2).maximize(model)
```

`CMAES` submits a full generation through `Model.log_prob_batch()`.  The
SciPy-based methods and Minuit are optional: install `moasarc[optimizers]`.

Numerical controls live in one flat moasarc object. `tol` and `reltol` mean
absolute and relative magnification error targets for every built-in engine;
the remaining controls tune lcbinint when it is selected.

```python
numerics = moasarc.Numerics(
    tol=1e-5,
    reltol=1e-4,
    source_bins="auto",
    inverse_ray_grid="auto",
)
model = moasarc.Model(event=event, physics=physics, numerics=numerics)
```

The public choices are `engine="auto"`, `"lcbinint"`, and `"vbm"`.
`auto` is the default when an event is supplied. For a static binary curve it
evaluates the calibrated finite-source rule once and freezes the resulting
epoch mask. Models with parallax or orbital motion remain on their fully
configured lcbinint curve, because the dataset sky/site state must not be
reduced to numerical options. Forced `vbm` obtains root-solve-free geometry
from that same configured curve, then performs only the finite-source
magnification in VBM.

`lcbinint` and `vbm` force one magnification implementation for comparison and
reproducibility. Triple lenses remain on lcbinint in `auto`; forced `vbm` is
currently binary-only. Inspect aggregate routing with
`model.engine_diagnostics()` and per-epoch decisions through
`model.magnification_engine.for_dataset(data).info(times, params)`.
`moasarc.available_engines()` reports what the current build provides.

For static `auto`, the frozen choice is dataset-local; datasets sharing a site
or passband do not share a mask, and a different time grid triggers a new pilot.
Sky coordinates, per-dataset ground/space sites, limb darkening, parallax,
orbital motion, and xallarap are translated internally. lcbinint's native
`magnification_batch()` and fused likelihood APIs retain one GIL-free compiled
call across a parameter batch; the fused path avoids materializing the full
walker-by-epoch matrix.

Gaussian and Student-t likelihoods are available. Gaussian flux treatment is
explicitly one of `fit`, `sample`, or `marginalize`; profile and marginal
likelihoods are not conflated.

External Galactic models use the independent gapmoe-style protocol:

```python
model.galactic_prior(
    galaxy,
    context=lambda params, likelihood: {
        "thS": theta_star(likelihood.fluxes),
    },
)
```

Providers expose `names`, `log_density()`, and optionally
`log_density_batch()`, `is_valid()`, and `sample_physical()`. Fixed-context
gapmoe terms use batch evaluation automatically. Contexts derived from fitted
flux run after the light-curve likelihood so they see the same per-position
auxiliary values.

### JIT theta-star + gapmoe integration

Flux uncertainty, theta-star scatter, and gapmoe hidden-variable integration
can be combined without a Python quadrature loop. The theta-star relation must
use `jax.numpy`; moasarc builds one compiled
`walker × flux-QMC × theta-star × gapmoe-QMC` evaluation.

```python
import jax.numpy as jnp

@model.theta_star(samples=256, seed=7)
def theta_star(fluxes):
    source_flux = fluxes["MOA"]["Fs"]
    return jnp.log(calibration * source_flux), jnp.asarray(0.08)

model.galactic_prior(galaxy, context={"vEarth": v_earth})
```

For an entirely JAX-expressible posterior, `JaxProblem` removes named-dict
composition from the hot path:

```python
problem = moasarc.JaxProblem(
    jitted_log_posterior,
    bounds,
    names=parameter_names,
).warmup(batch_size=32)  # half the walker count
```

Native backend batches can feed an eager JAX/gapmoe stage through DLPack:

```python
bridge = moasarc.NativeMagnificationJaxBridge(engine)
jax_magnification = bridge.magnification_batch(times, parameter_rows)
```

### Process-parallel walker evaluation

`ProcessPoolProblem` implements the same `Problem`/`Model` protocol and
splits `log_prob_batch()` across a persistent pool of worker processes, each
building its own independent `Model` once:

```python
def build_model():
    ...  # construct and return a moasarc.Model

pool = moasarc.ProcessPoolProblem(build_model, n_workers=8).warmup()
chain = moasarc.sample.EnsembleSampler(nwalkers=64, seed=0).run(pool, nsteps=2000)
pool.shutdown()
```

The process start method is always `spawn`; `fork` is rejected because native
lcbinint/VBMicrolensing/JAX state must not be inherited by a worker. For
`engine="auto"`, the first batch supplies one shared calibration sequence so
every worker freezes the same native routing mask and a fixed sampler seed is
reproducible regardless of worker count.

`build_model` must be a module-level function (or a `functools.partial`
wrapping one) so it can be pickled to each worker; a lambda or local closure
is rejected immediately at construction. `n_workers` defaults to half the
machine's logical CPU count (never all of them, since this typically runs
alongside other work) when omitted. Separate processes have separate
address spaces, so this works today without requiring lcbinint's root
solver or moasarc's own VBM bridge to be reentrant.

### Chains and persistence

Native chains provide `get_samples(flat=..., discard=..., thin=...)`, `tau()`,
`ess()`, and `summary()`. Autocorrelation uses a C++ radix-2 FFT. Conditional
gapmoe physical samples are materialized in compiled chunks and can be stored
with the chain:

```python
physical_chain = moasarc.materialize_physical(chain, model, chunk_size=512)
moasarc.save_chain(physical_chain, "chain.h5")
chain = moasarc.load_chain("chain.h5")
```

`HDF5Backend` provides append-only chunked storage for long-running external
samplers.

The bundled native sampler can stream bounded checkpoint chunks directly:

```python
with moasarc.HDF5Backend("chain.h5") as backend:
    state = sampler.run_to_backend(
        model, backend, nsteps=100_000, checkpoint_steps=64
    )
```

See [docs/architecture.md](docs/architecture.md) for component contracts and
the intended acceleration path.

## Build

```bash
cmake -S . -B build -DMOASARC_BUILD_PYTHON=ON
cmake --build build
ctest --test-dir build --output-on-failure
PYTHONPATH=build python -m pytest -q
```

## Dependency direction

```text
moasarc public API -> built-in auto router -> lcbinint + optional VBM runtime
```

`moasarc` C++ core never includes an lcbinint header. The private adapter is the
only layer allowed to import it; observations and physical configuration remain
moasarc-owned. When VBMicrolensing is installed at build time, its LGPL C++
source is compiled into a symbol-hidden private runtime used only by the router.
