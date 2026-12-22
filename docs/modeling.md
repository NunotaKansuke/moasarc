# Modeling reference

[RMDC 334943](../examples/RMDC_334943.ipynb) fits a static binary lens from a candidate solution.
[RMDC 321529](../examples/RMDC_321529.ipynb) fits spacecraft parallax on the same two-band data with a uniform amplitude prior and a joint gapmoe Galactic prior.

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
| `model.likelihood("profile")` | Fixed measurement errors. Solve source and blend flux by weighted linear least squares for each trial geometry. |
| `model.photometry(reference=...)` with `model.likelihood("gaussian")` | Sample band fluxes jointly. Declare flux priors and fix or model each residual error scale. |
| `model.uniform_parallax_amplitude(upper=2)` | Uniform amplitude from zero to the upper limit and isotropic direction, sampled using two Gaussian latent coordinates. Draws contain north and east components. |
| `model.theta_star(relation)` | Conditional source angular radius given sampled source fluxes. Supply the band calibration, extinction and model scatter. |
| `model.galactic_prior(provider)` | Evaluate the Galactic density in the posterior. After photometry, use `source_from_provider=True` for a joint provider that supplies calibrated flux and log angular-radius densities. This registers both flux supports and the sampled radius. |

Priors apply to physical parameters. The compiled target includes the
Jacobian for its sampler coordinates. Declare any desired additional joint
density with `model.factor(...)`. [Source-radius models](research/source-star-model.md)
and [Galactic provider contract](ecosystem/contract.md)

In static single-source gapmoe `joint_cmd` fits with sampled distances,
the sampler scales log angular radius using the CMD and the current source
distance. The physical prior and the sampled `theta_star` output keep the
same definitions.

## Inference

| Entry point | Use |
| --- | --- |
| `model.inference.optimize(initial_values=candidate)` | Optimize the compiled posterior. Use `least_squares` for a residual fit. |
| `model.inference.nuts(init_param=candidate)` | Start near one physical solution, prepare its local geometry, and sample with NumPyro. |
| `model.inference.smc(starts=candidates)` | Sample across modes with branch NUTS fits and tempered SMC. |
| `model.inference.fisher_laplace(initial_values=candidate)` | Local Gaussian approximation for fixed-error Gaussian residuals. |
| `model.inference.svi(init=laplace)` | NumPyro full-rank Gaussian approximation initialized from the local mode and covariance. |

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
from moasarc import SMCConfig
from moasarc.hmc import NUTSConfig

result = model.inference.smc(
    starts=candidates,
    nuts_config=NUTSConfig(
        num_chains=1, num_warmup=500, num_samples=500, initialization="local",
    ),
    config=SMCConfig(num_particles=512, output_dir="smc_run"),
)
```

If NUTS has already run, pass `branch_results=fits` in place of `starts` and
`nuts_config`. Every fit must share the same compiled `target`. To retain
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
supports the two notebooks. autodiff-vbm is an optional engine, installed
separately and chosen with `engine="vbm"`; its tests skip when it is not
installed. The [API example](../examples/api_pipeline.py) builds a two-band
model.
See the [installation instructions](../README.md#installation) and
[architecture](architecture.md) for dependency and API details.

Install the test extras with `python -m pip install -e '.[test,diagnostics]'`
and run `JAX_ENABLE_X64=1 python -m pytest -q`. Historical
[M1 contract checks](../tests/ecosystem/test_m1_contract.py) target their
[recorded native builds](../tests/ecosystem/fixtures/m1_static_binary_v1.json).
