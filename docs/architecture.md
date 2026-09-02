# HMC-first architecture

## Contract

The stable public contract is physical-space model construction:

```text
Event + Physics + physical parameters + priors + differentiable terms
                              |
                              v
                  ParameterizationPlan
                              |
                    decode + exact log|J|
                              |
                              v
                       CompiledTarget
                  log_density / value_and_grad
                              |
                              v
                        NumPyro NUTS
```

The user does not provide arbitrary reparameterization functions.  moasarc
maintains a finite set of tested chart families and records the selected chart
and coefficients with every result.

## Model layer

`Model` owns physical parameter declarations, fixed values, guards, and ordered
HMC terms. A callable term receives named physical values. Built-in components
expose a clean `log_density(values)` contract.

Priors are densities in physical space.  Each built-in prior supplies a
`jax_log_prob` implementation.  The HMC compiler adds the sampler-to-physical
Jacobian exactly once.

## Parameterization layer

`ParameterizationPlan` is composed of internal blocks.  Scalar blocks derive
their support transform from the prior.  Coupled blocks can replace several
physical parameters while preserving the same physical target.

Implemented coupled parallax blocks:

- `direct`: independent scalar support charts for `piEN`, `piEE`.
- `lb_logpolar`: smooth local Galactic tangent-plane log-polar chart.
- `lb_conditional`: finite-angle logistic coordinate plus an angle-conditioned
  whitened log radius, with the exact Jacobian from the MB21333 handoff.

`lb_conditional` coefficients are fitted from pilot samples and are never
silently reused across events.

## NUTS orchestration

`NUTS.run()` performs these stages when parallax is automatic:

1. Compile and gradient-check a direct target.
2. Run a short direct pilot.
3. Detect whether the radius stays away from zero and the angular support is
   ring-like.
4. Fit periodic Fourier models for conditional log-radius mean and scale.
5. Compile and gradient-check the new target.
6. Run production NUTS.
7. Retry at a higher target acceptance when the divergence fraction exceeds
   the configured threshold.

Every attempt remains attached to `HMCResult`; the selected production attempt
contains physical samples, sampler coordinates, extra fields, parameter
diagnostics, and parameterization metadata.

## Magnification and photometry

`Engine` freezes backend selection before the target is traced. Automatic
selection is dataset-local: uniform sources use autodiff-vbm and non-zero limb
darkening uses lcbinint. Both adapters consume the same physical VBM coordinate
convention, and backend-specific option objects never enter the public model.

`model.likelihood("profile")` defines the lightweight Gaussian profile target:
source and blend fluxes are solved together by weighted linear least squares at
each evaluation and are not posterior dimensions.

`model.likelihood("gaussian", base=...)` defines the physical joint target. It
samples every source and blend flux. The parameterization compiler replaces
independent source-flux coordinates with one log base flux plus log ratios to
the base, while retaining individual physical `Fs` priors and adding the exact
Jacobian. The distinction is part of the likelihood family; there is no
independent flux-mode switch or analytic-marginalization public path.

The default vbm route forces a fixed finite-source mask so a
parameter-dependent point/finite branch cannot introduce a discontinuity into
an HMC trajectory. `student_t` and `gp` are reserved joint families; GP kernel
selection is an option of the GP likelihood rather than an engine concern.

## Migration boundaries

The pre-refresh C++ `Problem`, DE/ensemble samplers, lcbinint router, LAPS/SMC
experiments, process pool, and Roman fixtures live on
`legacy-pre-hmc-refresh`.  They are not dependencies of the new package.

The next production components are:

1. Annual-parallax and circular-orbit engine adapters.
2. Source-magnified common SHO-GP.
3. Built-in circular-LOM `q` chart at a fixed reference epoch.
4. GAPMOE source-grid smoothing and physical-prior component.
5. Checkpoints and an immutable scientific-run manifest.
