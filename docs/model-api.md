# Build a model and keep its runs

Start with the [RMDC 334943 example](../examples/rmdc_model.py). From the repository root,
`python examples/rmdc_model.py` checks all 7,703 F146 observations at the same candidate
used by the [static notebook](../examples/RMDC_334943.ipynb). It does no sampling.

```python
import moasarc as m
from examples.rmdc_model import event, priors, candidate

model = m.Model(m.System(), m.Photometry(event), priors=priors)
print(model.summary())
print(model.check(candidate))
m.render_model(model)
```

`System` defines the shared physics. `Photometry` supplies all light curves in an
`Event`. The default fits a binary lens with a single source, profiles source and
blend flux separately for each dataset and uses its reported errors including
`k` and `emin`. Profiling maximizes the conditional likelihood over these fluxes.
It does not integrate them out. Supply physical priors or `fixed={...}` explicitly.

- `model.requirements()` lists missing values and which terms need them.
- `model.check()` reports missing, duplicate and unused parameters, circular
  dependencies and repeated data IDs. Compilation and inference enforce these
  checks automatically.
- `model.check(candidate)` also checks that the log density and automatic
  derivatives are finite at that point. Call `model.check(candidate).require()`
  to raise on failure. A finite gradient alone cannot establish its accuracy.
- `model.describe()` records the frame, priors, parameter ownership and data hashes.
  `m.render_model(model, "model.dot")` needs no external package. Notebook display
  and SVG, PDF or PNG export use Graphviz's `dot` executable.

## Choose the lens and source size

Use the same `Model`, flux treatment and inference methods for all three cases.
The [single-lens notebook](../examples/RMDC_291128.ipynb) compares Fisher and
NUTS on a finite-source transit.

| Static model | System | Numerical setting | Physical inputs |
| --- | --- | --- | --- |
| Point source, single lens (PSPL) | `m.System(m.MicrolensModel(lens="single"))` | `numerics=m.Numerics(finite_source="point")` | `t0, u0, tE` |
| Finite source, single lens (FSPL) | Same | Default | PSPL plus `rho` |
| Finite source, binary lens | `m.System()` | Default | FSPL plus `s, q, alpha` |

For example, with the same `event` and priors for the three PSPL parameters:

```python
single = m.System(m.MicrolensModel(lens="single"))
point = m.Model(single, m.Photometry(event), priors=point_priors,
                numerics=m.Numerics(finite_source="point"))
finite = m.Model(single, m.Photometry(event),
                 priors={**point_priors, "rho": m.LogUniform(1e-5, 3)})
```

Point-source photometry omits the radius. For a mix of point and finite
datasets pass a mapping of dataset names to `Numerics` and supply one shared
radius. Single-lens photometry uses fixed precision and supports linear
limb darkening. Binary integration tolerances do not apply to that kernel.

For parallax, set `parallax=True, t_ref=...` on `MicrolensModel`, supply
`Event.sky` and add `piEN, piEE` or an isotropic amplitude prior. Use the
event's time convention for `t_ref` and the same observer offsets when
comparing with standalone lcbinint.

Set `source="binary"` for two sources sharing `tE`. Without source motion,
add `t0_2, u0_2, flux_ratio` and replace `rho` with `rho1, rho2`. The secondary
to primary unlensed flux ratio is shared across datasets. To orbit the center
of mass, add `xallarap="circular_velocity"` and supply `source_mass_ratio`,
`xi_1, xi_2, w1, w2, w3` in place of `t0_2, u0_2`. The same sampler handles
both cases, including automatic cadence selection and full-data correction.

## Fit and revisit a result

```python
project = m.Project("runs/334943")
fit = model.nuts(candidate, num_warmup=500, num_samples=500, num_chains=2,
                 seed=334943, save=project)
print(project.summary())
```

`save` is optional. Each project run gets a new numbered directory.
The sampler chooses its interpolation grid and corrects proposals on all the data.
Check convergence before interpreting the draws.

With a physical start and joint Gaussian photometry, NUTS uses the expected
Fisher information of the fluxes and errors plus the local curvature of all
remaining terms, including priors and the chart Jacobian. For profiled fluxes
it estimates the curvature of the full profile target from gradients. The
initial metric sets the scale for warmup. The fitted density stays the same.
Inspect `fit.diagnostics["initialization"]["metric_method"]` for the method
used and `photometric_fisher_fallback` in the same record for any fallback.

```python
import numpy as np

run = project.run_for(fit)
samples, weights = run.posterior()
print(run.diagnostics)
point = run.start(model, index=0)
times = event[0].time
grid = np.linspace(times.min(), times.max(), 40001)
curve = model.predict(point, times=grid)["F146"]
```

Use `project.run_for(fit)` on the instance that saved the result. After restarting
Python, reopen the directory and use `project[run_id]` with the number from
`project.summary()`.

The grid uses the fluxes fitted at the observed epochs. For a different model of
the same event, `run.start(new_model, index=i)` transfers only shared sampled
physical parameters. The index selects one actual draw in flattened order.
For an optimization use `run.start(new_model)`. Different parallax frames require
explicit rebasing. `project.compare(1, 2)` shows changes in model declarations.
Callable names do not capture Python code or closure contents. Keep the model
source and data alongside the runs.

## Change the model

For parallax supply an event with sky coordinates and the required ephemerides.
Choose a reference epoch in the same time convention as the data. The default
reference observer is the common spacecraft when all light curves share one,
and Earth otherwise.

```python
lens = m.MicrolensModel(parallax=True, t_ref=t_ref, reference_observer="earth")
parallax = m.Model(m.System(lens), m.Photometry(sky_event),
                   priors={**priors, "piE": m.Isotropic(m.Uniform(0, 2))})
```

This draws a uniform magnitude and direction using the Gaussian radial chart.
For component priors, supply `piEN` and `piEE` in place of `piE`.

The [RMDC 321529 example](../examples/RMDC_321529.ipynb) declares the Galactic
model with calibrated joint fluxes and a parallax disk. moasarc computes
the observer velocity from the light curve's reference frame.

```python
joint = m.Model(
    m.System(lens),
    m.Photometry(event, flux="joint", reference="F146", blend=m.Flat()),
    m.Galactic(galaxy, mode="joint_cmd", calibrations=calibrations),
    m.Constraint("disk", ("piEN", "piEE"), lambda n, e: n*n + e*e < 4),
    priors=galactic_priors,
)
```

In `joint_cmd`, gapmoe supplies both source flux densities and the conditional
angular radius. In `conditional`, give `Photometry` separate proper `source`
priors. A stellar relation can supply the radius through `System(theta_star=...)`
when the provider leaves it to moasarc. Supply a `StellarModel` relation or a
function receiving one mapping of dataset names to source fluxes. The function
returns the mean and standard deviation of `ln(theta_star / mas)`.

## Share just one source flux

A separate observation can use a deterministic quantity of the same sampled
source flux. Here `external_loglike` represents independent data in the same
flux calibration. Other datasets keep both linear coefficients local.

```python
import jax.numpy as jnp

magnitude = m.Derived("mag_I", ("Fs_I",), lambda f: zp - 2.5*jnp.log10(f), unit="mag")
external = m.Observation("calibrator", ("mag_I",), external_loglike, data_ids=("followup",))
combined = m.Model(
    m.System(derived=(magnitude,)),
    m.Photometry(multiband_event, source={"I": source_prior}),
    external, priors=priors,
)
```

Each callable receives scalar values in input order and must work under JAX.
A `Derived` quantity adds no prior or Jacobian. Priors apply to the independent
physical variables. Repeated data IDs, including photometry dataset names, are
rejected. Use the original measurement IDs consistently.

## Inference on one definition

`model.optimize(candidate)` can initialize `model.nuts(optimum)`.
For a separate Gaussian approximation to a fixed-error residual model,
use `model.fisher(candidate)`. Its result can initialize `model.svi(fisher)`.
Calling either method is optional for NUTS.

For two solutions use `model.smc([close, wide], save=project)` to fit the
branches and combine them. To inspect each fit first, share one compiled target.

```python
target = model.compile(close)
branches = [
    model.nuts(start, target=target, seed=i, num_chains=1, save=project)
    for i, start in enumerate((close, wide))
]
combined = model.smc(branch_results=branches, save=project)
```

The [signed-impact example](../examples/RMDC_334943_SMC.ipynb) follows this
sequence. Each physical start gets its own initialization and warmup even
when the chart is shared. Reuse requires the live branch fits. Keep `jobs=1`
to retain interpolated cadence proposals. The saved SMC posterior includes
its weights. `run.posterior(recycled=True)` returns the pooled generations with
their own weights. A saved point starts a new fit and carries no posterior
density or sampler adaptation into it.
