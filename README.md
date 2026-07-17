# moasarc

`moasarc` is the user-facing, backend-neutral microlensing inference library.
It owns observations, coordinates, physical-mode configuration, posterior
composition, optimization, sampling, and persistence. For binary lenses its
default native engine chooses lcbinint or VBMicrolensing independently at each
source position; neither backend object appears in user analysis code.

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
`auto` is the default when an event is supplied. On the first parameter
position for each dataset/time grid it evaluates the calibrated finite-source
rule once and freezes the resulting epoch mask. If VBM owns a majority of that
first curve, later positions use VBM at those epochs and lcbinint at the
initially dangerous epochs without re-running the selector. Otherwise the
dataset locks to lcbinint. Limb-darkened and binary-source curves lock directly
to lcbinint because end-to-end benchmarks favor it. A non-finite/error result
from VBM is still retried by lcbinint deterministically.

`lcbinint` and `vbm` force one magnification implementation for comparison and
reproducibility. Triple lenses remain on lcbinint in `auto`; forced `vbm` is
currently binary-only. Inspect aggregate routing with
`model.engine_diagnostics()` and per-epoch decisions through
`model.magnification_engine.for_dataset(data).info(times, params)`.
`moasarc.available_engines()` reports what the current build provides.

The frozen choice is dataset-local; datasets sharing a site or passband do not
share a mask, and a different time grid triggers a new first-position pilot.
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
