# HMC-first architecture

## Contract

The stable public contract is physical-space model construction:

```text
Event + MicrolensModel + physical parameters + priors + differentiable terms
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
                     model.inference
              optimize / pathfinder / NUTS
```

The user does not provide arbitrary reparameterization functions.  moasarc
maintains a finite set of tested chart families and records the selected chart
and coefficients with every result.

## Model layer

`BayesModel` owns a required `MicrolensModel` reference, physical parameter
declarations, fixed values, guards, and ordered HMC terms. It is the Bayesian
model builder, not the observational data
object or the deterministic curve calculator. A callable term receives named
physical values. Built-in components expose a clean `log_density(values)`
contract.

`Event` owns observed datasets and event metadata. `MicrolensModel` is passed
explicitly to every `BayesModel` and owns the
physical curve calculation, the lens/source choices, and higher-order effect
switches. It provides magnification/flux predictions for plotting and
diagnostics without priors or a likelihood. `BayesModel.predict()` is the
convenient access point to that deterministic calculation.

All microlensing configuration stays in one object, using the LCBINT-style
`lens="..."` and `source="..."` choices alongside `parallax`,
`orbital_motion`, `xallarap`, and `t_ref`. Effect coefficients are still
ordinary `BayesModel` parameters and priors; the physical model does not
own their Bayesian declarations.

On the batch route, MOASARC's internal `PreparedGeometry` owns all trajectories,
observer projections and physical derivatives. Fixed ephemeris/observer work
is prepared once. A compiled parameter-to-geometry map feeds `(x,y,rho,q,s)` to
either engine, whose five-column Jacobian is chained by JAX in the same target.
The native engines own integration workspaces/caches, not event geometry.
LCBININT retains a worker-local magnifier and bounded exact-result cache;
changing engines requires no change to physical model arguments. See the
[geometry bridge contract](ecosystem/geometry-bridge.md) for supported effects,
parameter conventions, cache invalidation and the fixed-observation-time limit.

Photometric calibration already present in `LightCurveData` (`k` and `emin`)
stays in the data layer. Latent source/blend fluxes and conditional Bayesian
quantities such as `theta_star` are configured on `BayesModel` through
`photometry()` and `theta_star()`. The latter samples a
positive `theta_star` coordinate and adds a library-owned
`p(theta_star | source_flux)` relation; it does not accept a separate user
prior. `StellarModel` is a library facade for constructing the callable passed
to `theta_star()`; it is not an object attached to `BayesModel`. Its
surface-brightness builder accepts a user callback for dataset-specific
calibration and dereddening, while
`StellarModel.surface_brightness_relation()` remains a pure dereddened
colour--magnitude formula. The independent `moasarc.source_star` module also provides
`StellarModel.isochrone()`, a normalized conditional mixture from absolute
band magnitudes, radii, and explicit grid weights. Both approaches use the
same [source-star interface](research/source-star-model.md).

Priors are densities in physical space.  Each built-in prior supplies a
`jax_log_prob` implementation.  The HMC compiler adds the sampler-to-physical
Jacobian exactly once.

`model.prior(name, distribution)` is the user-facing declaration for one
sampled physical quantity and its prior.  It does not select an HMC
parameterization.  Additional joint density terms use `model.factor(...)`.

`model.inference` is the single public namespace for procedures that estimate
parameters or approximate/sample the posterior. `optimize()` maximizes the
complete sampler-coordinate density, `least_squares()` minimizes only declared
standardized residuals, `pathfinder()` builds Gaussian approximations from
L-BFGS history, and `nuts()` samples the compiled target. The result types stay
method-specific because a point estimate, residual fit, approximate draw set,
and Markov chains have different diagnostics.

`model.inference.nuts(init_param={...})` accepts optional user-supplied physical starting
values for one NUTS run. These values apply to sampled parameters, do not fix
parameters or alter their priors, and are support-validated before sampling.
For a joint photometric likelihood, source and blend fluxes are initialized by
a weighted two-coefficient linear fit at this physical model. The initial
snapshot is frozen when the target is compiled.

`NUTSConfig.inverse_mass_matrix` is an optional metric in the compiled sampler
coordinate order. MOASARC accepts either a positive diagonal vector or, with
`dense_mass=True`, a positive-definite dense matrix, and rejects dimension or
chart mismatches before NumPyro starts. It is an initial warmup metric unless
`adapt_mass_matrix=False` is explicitly requested; a metric from another chart
must not be reused without an explicit coordinate transformation.

`NUTSConfig.fisher_metric` is an opt-in initializer for this metric. It computes
the JAX Hessian of the compiled sampler-coordinate log density at the actual
starting point when second-order AD is available. For backends such as the VBM
FFI path that expose only first derivatives, it uses central finite differences
of that exact first gradient. In both cases it negates the result to form
observed posterior information, regularizes its eigenspectrum, and supplies
the resulting covariance to NumPyro. This is a local observed-information
approximation rather than an expected Fisher estimate. The target density,
physical decode, and Jacobian remain unchanged. The estimate's coordinate
names, derivative method/step, eigenvalues, regularization, and initial metric
are retained in `HMCResult.adaptation["initial_metric"]`.

`NUTSConfig.potential_evaluation="callback"` (the default) keeps the compiled
target's value-and-gradient executable behind a `jax.pure_callback` boundary
when NumPyro builds the NUTS kernel. A custom VJP forwards the exact compiled
gradient, so this is an execution/memory optimization rather than a numerical
approximation. `"inline"` preserves the older inlined potential path for
controlled comparisons. The callback path is reverse-mode only and uses
sequential callback evaluation for batched chains.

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

The independent `velocity_stereographic` orbit chart is documented in
[the ecosystem chart contract](ecosystem/velocity-stereographic-chart.md).
It samples `(DS_raw, z_v1, z_v2)`, maps to the old manual ratio block, and
adds only the old-wrt-new chart Jacobian. The companion
`CircularOrbitPhysicalAdapter` performs the explicit circular physical map to
GAPMOE's `(g1,g2,g3)` interface; it does not reinterpret those physical
values as latent coordinates and leaves GAPMOE's LC-to-physical Jacobian with
GAPMOE. It does not replace `linear` or the reserved `q` chart.

## Inference orchestration

Posterior optimization and Pathfinder run in the exact unconstrained chart
owned by `CompiledTarget`. This is the relevant density for HMC initialization:
it includes physical priors and the sampler-to-physical Jacobian. Pathfinder
reconstructs a bounded L-BFGS inverse-Hessian history, evaluates candidate
Gaussian approximations with Monte Carlo ELBO estimates, and uses mixture
importance resampling across paths. It does not require second derivatives.
When Pathfinder initializes NUTS, its sampler-coordinate covariance is also
used as the initial warmup metric unless an explicit metric is configured.
An already compiled target can be supplied as
`model.inference.pathfinder(target=target)`, which reuses its value/gradient
executable instead of compiling the model a second time.  An
`initial_covariance` in the target's sampler-coordinate order can seed the
first inverse-Hessian approximation; diagonal vectors, dense matrices, and
objects exposing `.covariance` are accepted.  This is the handoff point for a
Fisher estimate or a covariance transported from a legacy chain.
Path starts use `PathfinderConfig.start_strategy="auto"` by default: a
single-path run starts exactly at the compiled target's initial position, the
first path of a multi-path run does the same, and later paths use covariance-
shaped jitter when a covariance is available.  `"center"` and `"jitter"`
provide explicit deterministic-center and all-path-jitter policies.

Residual least squares has a separate numerical contract within the same
namespace. A likelihood must expose `jax_residuals(values)`; built-in Gaussian
light-curve likelihoods return standardized photometric residuals. Other
log-density factors are reported as ignored rather than silently folded into
chi-square.

`model.inference.nuts()` delegates to the internal NUTS runner, which performs these
stages when parallax is automatic:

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
selection remains dataset-local: uniform sources use autodiff-vbm and
limb-darkened sources use lcbinint. An explicit `engine="vbm"` may use the
LD-capable autodiff-vbm build for fixed linear limb darkening (`d=0`); the
two-coefficient square-root profile remains an LCBININT route. Both adapters
consume the same physical VBM coordinate convention, and backend-specific
option objects never enter the public model.

`model.likelihood("profile")` defines the lightweight Gaussian profile target:
source and blend fluxes are solved together by weighted linear least squares at
each evaluation and are not posterior dimensions.

For limb-darkened `auto`/LCBININT batch curves, the native trajectory dispatcher
selects point-source, hexadecapole, or inverse-ray finite-source evaluation per
epoch. The explicit autodiff-vbm linear-LD adapter remains an all-contour route
until its backend exposes an epoch-level point/hexadecapole mask.

`model.photometry(reference=...)` configures the source-flux reference and
`model.likelihood("gaussian")` defines the physical joint target. It samples
every source and blend flux. The parameterization compiler replaces independent
source-flux coordinates with one log reference flux plus log ratios to the
reference, while retaining individual physical `Fs` priors and adding the
exact Jacobian. Callers may select
`flux_parameterization="baseline_source"` to use the better-conditioned
coordinates `(Fs, Fbase)` with `Fbase=Fs+Fb`; the physical likelihood and all
downstream components still receive `Fb=Fbase-Fs`. The blend prior remains a
prior on physical `Fb`, and the unit determinant of the `(Fs,Fbase)` to
`(Fs,Fb)` map is not counted twice. The default
`flux_parameterization="baseline_source"` is the default; the explicit
`flux_parameterization="independent"` value remains only as a compatibility
escape hatch for old targets.

Joint Gaussian models retain the legacy `log_k_<dataset>` route by default.
For raw quoted errors, callers can select
`model.photometry(reference=..., noise="absolute_ratio")` and declare one
positive `error_scale_<dataset>` and one positive
`error_floor_ratio_<dataset>` prior per dataset. If

```text
sigma_star = geometric_mean(quoted sigma_i)
A = error_scale = K sigma_star
r = error_floor_ratio = S / A
```

then the likelihood uses
`sigma_eff_i = A * sqrt((sigma_i/sigma_star)^2 + r^2)`. The chart is owned by
MOASARC, while priors remain caller-owned; `LogFlat` for `A` gives the
scale-invariant `p(A) proportional to 1/A` choice. The decoded physical
values are available through `LightCurveLikelihood.noise_parameters(values)`.
The `emin` field on `LightCurveData` is only the legacy fixed-data floor and
must not be interpreted as the sampled final-unit `S` in this route.

The default vbm route calibrates and freezes a fixed point/finite-source mask
at the compile boundary so a parameter-dependent branch cannot introduce a
discontinuity into an HMC trajectory. Explicit masks remain caller-owned.
The VBM linear-LD ABI has point-source and finite-contour branches; it does
not provide LCBININT's hexadecapole/inverse-ray ladder. `student_t` and `gp`
are reserved joint families; GP kernel selection is an option of the GP
likelihood rather than an engine concern.

## Galactic physical route

`model.galactic_prior(provider)` is the early switch into the physical/Galactic
model route. The provider contract is intentionally narrow: it exposes
`names`, an iterable of model-parameter names, and
`log_density(values)`, which returns one scalar density from the decoded
physical-value mapping. The provider can therefore use `Fs_<dataset>`,
`theta_star`, and explicitly declared physical parameters without seeing
sampler coordinates.

The declaration is allowed before the rest of the model is assembled. At
compile time it requires joint source/blend photometry, an explicit
`@model.theta_star` relation, and `likelihood("gaussian")`; profile likelihood
is deliberately incompatible with this route. The adapter is the HMC boundary
for a GAPMOE-style provider. It does not yet implement the concrete GAPMOE
source-grid or Galactic population calculation itself.

## Migration boundaries

The pre-refresh C++ `Problem`, DE/ensemble samplers, lcbinint router, LAPS/SMC
experiments, process pool, and Roman fixtures live on
`legacy-pre-hmc-refresh`.  They are not dependencies of the new package.

The next production components are:

1. Annual-parallax and circular-orbit engine adapters.
2. Source-magnified common SHO-GP.
3. Built-in circular-LOM `q` chart at a fixed reference epoch.
4. Concrete GAPMOE source-grid smoothing and Galactic population provider.
5. Checkpoints and an immutable scientific-run manifest.
