# Modeling reference

[Build a model](model-api.md) · [Static fit](../examples/RMDC_334943.ipynb) · [Parallax and gapmoe](../examples/RMDC_321529.ipynb) · [Two modes](../examples/RMDC_334943_SMC.ipynb)

## Observations and geometry

Group light curves in an `Event`. Each `LightCurveData` holds observation
times, fluxes and one-sigma flux errors. Use a unique name for each dataset.
Set the event sky position and observer for parallax. Spacecraft ephemerides
use full JD, geocentric RA and Dec in degrees, and distance in AU. Use the
same time origin for the observation times, `t0` and `t_ref`.

A single-spacecraft parallax model defaults to the spacecraft reference
frame. Ground or mixed-observer data default to Earth. Set
`reference_observer="earth"` explicitly for a candidate and Galactic
velocity in the Earth frame. Use `rebase_parallax_reference` when moving an
existing solution between frames. [Geometry conventions](ecosystem/geometry-bridge.md)

## Photometry and physical priors

| Choice | Interpretation |
| --- | --- |
| `Photometry(event)` | Use the reported errors. Profile the source and blend flux by weighted least squares at each geometry. |
| `Photometry(event, flux="joint", reference=...)` | Sample band fluxes. Declare flux priors and fix or model each log error scale. |
| `"piE": Isotropic(Uniform(0, 2))` | A uniform amplitude and isotropic direction, sampled in two Gaussian coordinates. Draws contain north and east components. |
| `System(lens, theta_star=relation)` | Conditional source angular radius given sampled source fluxes. Supply calibration, extinction and model scatter. |
| `Galactic(galaxy, mode="joint_cmd", calibrations=...)` | Evaluate the Galactic density at each draw. By default the provider supplies the source fluxes and angular radius together. |

Priors apply to physical parameters. The compiled target includes the
Jacobian for its sampler coordinates. Use `Observation` for an independent
likelihood and `Constraint` to restrict the joint support.
[Source-radius models](research/source-star-model.md)
and [Galactic provider contract](ecosystem/contract.md)

In static single-source gapmoe `joint_cmd` fits with sampled distances,
the sampler scales log angular radius using the CMD and the current source
distance. The physical prior and the sampled `theta_star` output keep the
same definitions.

When gapmoe reports the distance limits of its proper-motion table, moasarc
intersects them with the distance priors for sampling. It enforces
`DL < DS` for sampled distances and derives the allowed `DS` interval from
`DL = DS / (1 + DS * theta_star * piE / rho)` for parallax fits.
The transform includes its Jacobian and preserves the physical density.
Choose initial distances strictly inside the allowed intervals.

## Inference

| Entry point | Use |
| --- | --- |
| `model.optimize(candidate)` | Optimize the compiled posterior. |
| `model.nuts(candidate)` | Initialize the local metric and sample with NumPyro. |
| `model.smc(candidates)` | Fit each branch with NUTS and sample across modes with tempered SMC. |
| `model.fisher(candidate)` | Construct a local Gaussian approximation for fixed-error residuals. |
| `model.svi(fisher)` | Initialize NumPyro full-rank Gaussian SVI from that approximation. |

For supported photometry, NUTS selects interpolation nodes before warmup,
uses them for proposals, and applies a Metropolis correction using all
observations. Fixed relative weights allow a blockwise QR reduction.
Sampled additive error floors require evaluation of the current variances.
Inspect `result.diagnostics["cadence"]` for actual node counts and correction
acceptance. Use `cadence="off"` to measure a full-data run.
NUTS evaluates lcbinint models inline in the JAX transition by default.

Report the number of chains, warmup and retained draws **per chain**. Check
divergences, R-hat, and parameter-specific bulk and tail ESS. Treat alternate
lens solutions as separate fits. Draw counts alone cannot estimate their
relative probabilities.

SMC samples one continuous posterior across candidate regions. The model
defines the density through its priors, likelihoods, and any joint factors.
Pass physical parameter dictionaries, optimization results, or sampler
positions as `starts`. Each start seeds a NUTS fit on the common target.
When a start is an optimization result, SMC can reuse its compiled target.

```python
result = model.smc(candidates, num_warmup=500, pilot_samples=500, num_particles=512)
```

To reuse completed NUTS fits, call `model.smc(branch_results=fits)`.
Every fit must share the same compiled `target`. To retain
the frozen photometric interpolation proposals, run the fits in-process
with `jobs=1`. `result.branch_results` exposes the NUTS fits for inspection
or reuse.

Each completed chain fits a flow with a Student-t base. The equally weighted
mixture `r` defines the tempering path `r(z) ** (1 - beta) * target(z) ** beta`. Mixture Metropolis
proposals run at every temperature. After resampling and at the final
temperature, NUTS reuses the branch metrics, step sizes, and available
interpolation plans. One endpoint Metropolis test accounts for the full-data
density and the probability of choosing that branch geometry. The order of
the two updates is randomized to preserve detailed balance at fixed temperature.
Use `result.samples` and `result.weights` for summaries of the primary
posterior at `beta=1`. For example, `result.weights[result.samples["s"] > 1].sum()`
estimates the probability of `s > 1`. The reference component labels
identify proposal geometries. `log_evidence` estimates the log normalizer
of the compiled target, with the normalization conventions supplied by the model.

`result.recycled.samples` and `result.recycled.weights` give a second
weighted posterior estimate. It reweights the initial population and all
later generations using their tempered densities and normalizer estimates.
This uses cached log densities. `result.recycled.source_beta` gives the
original temperature of each particle. With `output_dir` set, the two
estimates are saved as `smc_posterior.npz` and `smc_recycled_posterior.npz`.

## Engines and development

lcbinint on CPU with float64 is the default engine (`engine="auto"`) and
supports all three notebooks. autodiff-vbm is optional. Install it separately
and select it with `engine="vbm"`. The [API example](../examples/api_pipeline.py) builds a two-band
model.
See the [installation instructions](../README.md#installation) and
[architecture](architecture.md) for dependency and API details.

Install the test extras with `python -m pip install -e '.[test,diagnostics]'`
and run `JAX_ENABLE_X64=1 python -m pytest -q`. Historical
[M1 contract checks](../tests/ecosystem/test_m1_contract.py) target their
[recorded native builds](../tests/ecosystem/fixtures/m1_static_binary_v1.json).
