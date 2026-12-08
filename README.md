# moasarc

moasarc is an HMC-first microlensing model builder.  Users declare physical
parameters, priors, observations, and differentiable model terms.  moasarc
chooses supported sampler coordinates, includes their exact Jacobians, and
runs NumPyro NUTS.

## Fit an event

Use the package in `python/moasarc` for new Python analyses. Start with the
observation times, fluxes and uncertainties for one dataset. The same
`BayesModel` accepts an `Event` for multi-dataset photometry.

```python
import jax
import moasarc

jax.config.update("jax_enable_x64", True)  # native batch uses CPU/float64

data = moasarc.LightCurveData(time, flux, flux_err, name="KMTA")
microlensing = moasarc.MicrolensModel(lens="binary", source="single")
model = moasarc.BayesModel(
    data=data,
    microlensing=microlensing,
    engine="lcbinint",
)
model.prior("t0", moasarc.dist.Normal(9488.0, 20.0))
model.prior("tE", moasarc.dist.LogUniform(1.0, 1000.0))
model.prior("u0", moasarc.dist.Normal(0.0, 1.0))
model.prior("alpha", moasarc.dist.Uniform(-3.1416, 3.1416))
model.prior("s", moasarc.dist.LogUniform(0.1, 10.0))
model.prior("q", moasarc.dist.LogUniform(1e-5, 1.0))
model.prior("rho", moasarc.dist.LogUniform(1e-5, 0.1))
model.photometry(reference="KMTA")
model.prior("Fs_KMTA", moasarc.LogNormal(1.0, 1.0))
model.prior("Fb_KMTA", moasarc.Normal(0.0, 5.0))
model.fixed("log_k_KMTA", 0.0)
model.likelihood("gaussian")

result = model.inference.nuts(
    init_param=candidate,  # mapping of physical parameters for one local solution
    num_warmup=1000,
    num_samples=1000,
    num_chains=4,
)

physical_samples = result.samples
```

For [Fisher and full-rank SVI](#full-rank-svi-and-event-specific-cadence),
[corrected cadence sampling](#observation-time-interpolation), or an
[existing C++ configuration](#native-photometry-configurations), use the
corresponding workflow below.

## Inference

With event data and a physical `init_param`, `model.inference.nuts()` prepares
the geometry of that solution once per sampler chart. It fits a local posterior
mode, estimates regularized curvature of the complete log posterior, and runs
warmup in whitened coordinates. The posterior includes the declared priors and
chart Jacobian. Each chain receives its own random momentum and warmup. When an existing
parallax pilot supplies draws, MOASARC encodes them in the production chart.
It widens a direction only by the excess spread seen in both halves.

For joint Gaussian photometry with a sampled scale and a half-Cauchy or
symmetric Cauchy floor, preparation profiles the band fluxes at a range of
floors with the candidate lens held fixed. This gives an inexpensive proposal
for the start and the scale/floor covariance. The full density checks the
proposed start. Excess profile width can widen the local noise block. See
`result.diagnostics["initialization"]` for the profile covariances, choice of
starting point, optimizer evaluations, curvature method and preparation time.

Use `initialization="manual"` to run ordinary NUTS for comparison.
`initialization="local"` also enables preparation on a compiled target or
a custom posterior. Supplying an initial metric, sampler positions or a
separate initializer keeps the explicit workflow under caller control.

For a corrected interpolation run from the same physical candidate, use
`cadence = model.prepare_cadence(initial_values=candidate, initialization="local")`.
The local fit and two finite nearby test positions (when available) inform
interpolation nodes. Repeated `cadence.sample(warmup=..., draws=..., seed=...)`
calls reuse the prepared centre, metric and nodes. The outer acceptance
step uses all observations.

### Optional Pathfinder initialization

An already compiled target can be optimized and handed to Pathfinder without
recompilation or chart conversion:

```python
target = model.compile()
mode = model.inference.optimize(target=target)
approx = model.inference.pathfinder(target=target, initial_position=mode)
```

`initial_position` is a sampler-coordinate vector or an
`OptimizationResult` from the same target.

For a target that has already been compiled (for example after a Fisher
metric or legacy-chain transport step), pass it back to Pathfinder together
with a covariance in that target's sampler-coordinate order.  This avoids a
second `model.compile()` and carries the metric into the L-BFGS Gaussian:

```python
target = model.compile()
approx = model.inference.pathfinder(
    target=target,
    initial_covariance=transported_covariance,
    num_paths=1,
    num_draws=64,
)
result = model.inference.nuts(init=approx)
```

`initial_covariance` accepts a diagonal vector, a dense positive-semidefinite
matrix, or an object exposing `.covariance`.  It must use the same sampler
coordinate order as `target`; Pathfinder regularizes its eigenvalues to the
configured bounds before applying L-BFGS history updates.

Path starts are controlled by `PathfinderConfig.start_strategy`.  The default
`"auto"` uses the compiled target's initial position exactly for a single path
and for the first path of a multi-path run; later paths use covariance-shaped
jitter when an initial covariance is supplied.  Use `"center"` to start every
path at the initial position, or `"jitter"` to request jitter for every path.
With no covariance, jitter falls back to sampler-coordinate independent noise.

`optimize()` and `pathfinder()` operate on the same sampler-coordinate
`CompiledTarget` used by NUTS, including physical priors and exact chart
Jacobians. `least_squares()` is deliberately different: it minimizes only the
standardized residual vector exposed by the likelihood and therefore excludes
priors, chart Jacobians, and Gaussian normalization terms. Its supported
backends are SciPy `trf` and `lm`.

Multi-path Pathfinder runs independent L-BFGS trajectories, selects a local
Gaussian on each path by a Monte Carlo ELBO estimate, and importance-resamples
from their mixture. The returned sampler-coordinate draws can initialize
separate NUTS chains without collapsing them to one mode, and the approximate
covariance seeds the NUTS warmup metric unless the caller supplies one.
Single-path
Pathfinder returns direct draws from its selected Gaussian. `model.nuts()` and
`model.sample()` remain compatibility shortcuts for `model.inference.nuts()`.

`model.prior(name, distribution)` declares a sampled physical quantity and
its prior.  The HMC support transform and any coupled parameterization are
chosen internally by moasarc.  `model.factor(...)` is reserved for an
additional joint log-density term.

`init_param` supplies optional physical starting values for one NUTS run. It
applies only to parameters declared with `model.prior(...)`; it does not fix
those parameters or change their priors. A mapping is useful for a locally
optimized non-linear reference model:

```python
result = model.inference.nuts(
    init_param={
        "t0": 9481.6,
        "tE": 17.8,
        "u0": 0.53,
    },
)
```

For a joint photometric likelihood, source and blend fluxes are initialized by
an automatic weighted two-coefficient linear fit at this physical model. Thus
the user normally supplies the nonlinear microlensing parameters through
`init_param`, while moasarc derives each dataset's initial `Fs` and `Fb`.

### Full-rank SVI and event-specific cadence

MOASARC builds the posterior once, including the physical priors, coordinate
Jacobians and observing geometry. Each inference entry point uses that target:

| Entry point | Implementation | Result |
| --- | --- | --- |
| `model.inference.nuts(init_param=best_fit)` | MOASARC initialization and NumPyro NUTS | Posterior chains for event analysis |
| `model.inference.fisher_laplace(initial_values=best_fit)` | MOASARC Gauss–Newton curvature at the local posterior mode | Local Gaussian approximation for fixed-error Gaussian residuals |
| `model.inference.svi(init=laplace)` | NumPyro full-rank Gaussian (`AutoMultivariateNormal`) | Variational approximation in the same sampler coordinates |

NUTS can start directly from a physical solution. For a quick local approximation
with fixed errors and profiled or sampled linear fluxes, use:

```python
laplace = model.inference.fisher_laplace(initial_values=best_fit)
guide = model.inference.svi(init=laplace, seed=12)
```

Fisher–Laplace combines the standardized residual Jacobian with the curvature
of the remaining log density. Its `relative_width_change` diagnostic compares
marginal widths after halving the finite-difference step. SVI starts at the
Fisher mode with the full Fisher covariance by fitting in whitened coordinates.
Its `elbo_improvement` diagnostic compares the final and initial Gaussians on
fresh paired draws. Both results expose decoded physical draws in `samples`
and sampler-coordinate `covariance`.

With sampled errors or a marginalized likelihood, the full posterior's observed
Hessian can supply the initial covariance for SVI:

```python
target = model.compile(initial_values=best_fit)
mode = model.inference.optimize(target=target)
metric = moasarc.estimate_fisher_covariance(target, position=mode.sampler_position)
guide = model.inference.svi(target=target, initial_position=mode,
                            initial_covariance=metric, seed=12)
```

For Gaussian photometry, the guide can also initialize a corrected cadence
chain. Physical pilots around distinct candidate trajectories help resolve
caustic structure. Set `max_gap` in days to split observing windows and
use `share_nodes=True` for compatible pointwise bands with fitted floors.
A separate proposal engine or looser proposal tolerance affects node costs.
The outer acceptance step evaluates the original full photometric target.

```python
cadence = model.prepare_cadence(target=target, pilots=[mode.init_param],
                               max_gap=0.12, proposal_engine="vbm")
chart = moasarc.AffinePreconditioner.from_inverse_mass_matrix(guide.mean, guide.covariance)
draws = cadence.sample(warmup=100, draws=500, seed=12, preconditioner=chart,
                       initial_position=guide.initial_positions(1))
```

For orbital events with sharp far-wing gradients, an optional
`farfield=moasarc.FarFieldProposal(u_cut=4, width=0.5, origin="frame")`
smoothly blends the binary curve into a point lens between separations 4 and
4.5 in Einstein-radius units at the proposal nodes. Choose the origin
appropriate for the engine frame. The OB171630 sigmoid blend is available
with `transition="sigmoid"` and its event-specific width. Compare correction probabilities, actual
moves, divergences, tree depth, ESS and elapsed time on the event of interest.

### Observation-time interpolation

For a Gaussian or profile photometric likelihood, a single chain can use
observation-time interpolation during NUTS and a full-data MH correction.

```python
cadence = model.prepare_cadence(pilots=[best_fit], tolerance=3e-6)
chain = cadence.sample(warmup=100, draws=500, seed=7, max_tree_depth=8)
physical = cadence.full.decode_samples(chain["position"])
```

For caustic crossings with a full lcbinint target, use
`proposal_engine="vbm"` and optionally
`proposal_numerics=moasarc.Numerics(tol=1e-4, reltol=1e-4)` in
`prepare_cadence`. Pilots and the outer correction use the original model and
its numerical settings. Check correction probabilities and movement for each
event when changing the node solver.

Supply pilot dictionaries in physical model parameters. The initial point is
included automatically. The tolerance is measured in photometric sigma at
the pilots. With fixed relative weights, each block stores a QR factor for
the interpolated Gaussian likelihood. With fitted additive floors, the
proposal interpolates magnifications to each exposure and evaluates its
current variance and Gaussian normalization. The outer correction uses the
full target at all observation times.

Inspect `exact_logp - approx_logp`, `correction_prob`, `moved` and the inner
`accept_stat`. The matched benchmark is `scripts/benchmark_cadence.py`;
pass `--caustic` for a caustic-crossing example.

## Native photometry configurations

Existing native photometry configs run from the same Python package through
`moasarc.native.nuts(config_path, executable=driver_path, num_chains=4,
num_warmup=200, num_samples=500, cadence_tolerance=3e-6)`. The installed
`purecpp_nuts` executable owns the native posterior and sampler. The result
contains physical samples and transition diagnostics indexed by chain and
draw, plus the exact command and driver log. Use the experiment's specific
driver when reproducing a run with a custom LCBININT build.

The native driver's `--serve-target` option (pure_cpp commit `8fc10e8`) keeps its full likelihood and
whitening transform available to the same full-rank SVI optimizer. The
config sets the whitening policy. With `whitening regularized_mode`, zero
and the identity covariance in the native coordinates represent the initial
mode-based Fisher approximation. The native driver's diagnostics go to stderr.

```python
with moasarc.native.target(config_path, executable=driver_path) as target:
    guide = target.svi(num_steps=160, seed=12)
physical_draws = guide.samples
```

## Magnification engines

The public model always uses physical VBM coordinates
`t0, tE, u0, alpha, s, q, rho`. Backend details stay behind `Engine`:

| selection | behavior |
| --- | --- |
| omitted on `BayesModel` | LCBININT |
| `engine="auto"` | uniform or unspecified source uses `vbm`; limb-darkened source uses `lcbinint` |
| `engine="vbm"` | force autodiff-vbm; supports fixed linear limb darkening when the LD-capable build is installed |
| `engine="lcbinint"` | force lcbinint for uniform or limb-darkened sources |

For an `Event`, automatic selection is made independently for each dataset and
then frozen before target compilation. Inspect it with
`model.engine_diagnostics()`. Ordinary finite/point evaluation now uses the
explicit whole-curve batch route for both engines, including through
`BayesModel.predict`, likelihoods and HMC. This changes the default numerical
target from the historical wrappers; use `Numerics(execution="legacy")` for
explicit compatibility. It does not change physical coordinates or priors.

The VBM adapter accepts both the ecosystem M1 native ABI and newer
`autodiff_vbm.binary_mag_from_trajectory` builds. For fixed linear limb
darkening it additionally requires the matching
`binary_mag_limb_darkening_from_trajectory` API; two-coefficient profiles
remain on LCBININT.

For the normal `engine="auto"`/LCBININT limb-darkened route, the native
trajectory dispatcher chooses `point_source`, `hexadecapole`, or an
inverse-ray finite-source method independently at each epoch. The ordinary
batch path therefore does not force the complete light curve through finite
source integration. Explicit `engine="vbm"` linear-LD freezes VBM's own
point/finite criterion once at preparation and reuses that mask throughout
the HMC target. VBM's LD ABI has no hexadecapole branch, so its finite rows
use the finite-contour LD integrator; use `auto`/LCBININT when hexadecapole or
inverse-ray routes are desired.

Configure the normal route without importing either native library:

```python
numerics = moasarc.Numerics(tol=1e-4, reltol=1e-4, grad_tol=3e-4,
                           warn_on_uncertified=False)
model = moasarc.BayesModel(
    data=data,
    microlensing=microlensing,
    engine="auto",
    numerics=numerics,
)
prediction = model.predict(values)
configuration = model.engine_diagnostics()  # no magnification evaluation
detailed = model.predict(values, diagnostics=True)  # one solve, not two
status = detailed[data.name].diagnostics["status"]
```

Prepare a model once and reuse it. Each dataset retains its resolved adapter
and JIT target; identical batch configurations share that adapter within the
model, while stateful legacy instances stay separate. Physical values remain dynamic. Ordinary execution has one
forward native call per dataset; a JVP uses one value/Jacobian call, not a
separate forward solve. Diagnostic array summaries are opt-in and stay outside
the normal hot path. VBM forward-only gradient errors are unavailable (NaN),
not zero. `diagnostics=True` is a forward inspection route; differentiate the
ordinary prediction route instead. `strict=True` is an explicit diagnostic choice; defaults preserve
computed approximate results and keep warnings off.

Pass either one shared `Numerics` or an exact dataset-name mapping of
`Numerics` objects. Dataset limb darkening is packed automatically. Advanced
`evaluation_plan` remains available for fixed masks; conflicting flat controls
are rejected. Model configuration is fixed once prepared: build a new model
to change data/engine/numerics, rather than silently reusing a stale likelihood.
Treat observation arrays as immutable after preparation/compilation; in-place
edits of array contents are not tracked by the configuration guard.

`execution="auto"` also preserves legacy execution when inverse-ray controls
such as `source_bins` are explicitly supplied, or for adaptive prediction.
`execution="batch"` rejects legacy-only options. LC-only controls cannot be
applied to VBM: use per-dataset settings when mixing engines. Adaptive source
selection is prediction-only, not a fixed likelihood target. No runtime
failure causes a silent switch to another engine or numerical method.

For repeated static-binary evaluations, opt into the engine preparation route
with `Numerics(execution="prepared")` (the `"warmup"` spelling is accepted as
an alias). `BayesModel.compile(initial_values=...)` or `model.prepare(values)`
calibrates one LCBININT route plan and shares it between prediction and
likelihood. The plan is accepted only after value and geometry-Jacobian checks;
otherwise the report says why it was rejected and the ordinary algebraic route
continues. VBM uniform-source preparation remains `jit_only`; its linear-LD
adapter now reports a frozen point/finite route plan. Dynamic lens separation
(`s(t)`) is not forced through a static plan: finite-source orbital batches use
LCBININT's native trajectory dispatcher, while point-only batches keep the
point plan. This route remains opt-in and must pass the same value and
geometry-Jacobian gate.

When the optional LCBININT JAX extension is built, point-source groups use a
batched native FFI with the engine's existing warm-start root cache; developer
builds without that symbol use the differentiable JAX fallback. A certified
planned batch does not eagerly evaluate the algebraic fallback, while any
invalid support certificate conservatively selects that fallback for the whole
batch. No unsupported or failed route is converted into a NaN prediction.

The batch runtime is CPU/float64; enable JAX x64 before constructing models.
The [runnable API example](examples/api_pipeline.py) demonstrates two bands,
prediction, diagnostics and posterior compilation without starting a sampler.

## Likelihoods

Flux treatment follows the likelihood family rather than a separate switch:

```python
# Fast Gaussian profile target. Fs/Fb are solved linearly at each evaluation.
model.likelihood("profile")

# Joint Gaussian posterior. All Fs/Fb are sampled.
model.photometry(reference="MOA_Red")
model.likelihood("gaussian")
```

The physical/Galactic route is selected by declaring a Galactic prior on the
model.  This declaration is intentionally early; it switches the model to
the joint physical route and is checked when the model is compiled:

```python
model.galactic_prior(galactic_model)
```

The provider must expose parameter `names`, scalar `log_density(values)` and
metadata declaring its mode, units, event-rate ownership and interpolation.
`values` contains decoded physical parameters,
including every sampled source flux and `theta_star`, so the provider does not
need to know about HMC coordinates. A physical model must register
`model.photometry(reference=...)` and joint `model.likelihood("gaussian")`.
The conditional mode also requires an explicit `model.theta_star` relation;
in `joint_cmd` mode the provider owns that conditional and calibrated source
fluxes use `CmdFluxSupport`, not an extra independent CMD prior. Incompatible
ownership is reported at compile time. Ordinary profile and Gaussian models do not enter this route
unless `galactic_prior()` is called.

`profile` is the low-dimensional route: it uses the fixed data-level errors and
solves `Fs`/`Fb` by weighted linear least squares at every evaluation. It does
not add photometric parameters to the HMC target.

`gaussian` is the joint Bayesian route. Configure photometry, then explicitly
declare source/blend flux priors and residual-scale priors or fixed values.
The following numbers illustrate normalized synthetic flux, not event defaults:

```python
model.photometry(reference="MOA_Red")
model.prior("Fs_MOA_Red", moasarc.LogNormal(1.0, 1.0))
model.prior("Fb_MOA_Red", moasarc.Normal(0.0, 5.0))
model.fixed("log_k_MOA_Red", 0.0)
model.likelihood("gaussian")
```

Repeat these declarations for every dataset. Fixed `k`/`emin` error
renormalization belongs to `LightCurveData`. The joint residual multiplier is
represented by `log_k_<dataset>`; declare its prior explicitly or fix it to zero
to retain the quoted errors. No implicit improper flux/noise prior is inserted.

For raw quoted errors, the joint likelihood also supports the explicit
absolute-scale/ratio chart:

```python
model.photometry(reference="MOA_Red", noise="absolute_ratio")
model.prior("error_scale_MOA_Red", moasarc.LogFlat())
model.prior("error_floor_ratio_MOA_Red", moasarc.HalfCauchy(1.0))
model.likelihood("gaussian")
```

For each dataset `d`, MOASARC defines

```text
sigma_star = geometric_mean(quoted_flux_err)
A_d = error_scale_d = K_d * sigma_star
r_d = error_floor_ratio_d = S_d / A_d
sigma_eff_i = A_d * sqrt((sigma_i/sigma_star)^2 + r_d^2)
```

Thus the physical values recovered by
`LightCurveLikelihood.noise_parameters(values)` are
`k = error_scale / sigma_star` and `S = error_scale * error_floor_ratio`.
The `emin` stored on `LightCurveData` remains the legacy fixed-data
quadrature floor and is not the sampled `S` in this route. The raw quoted
error array must therefore be passed without reapplying a historical
`.norm` correction.

The physical samples contain every `Fs_<dataset>` and `Fb_<dataset>`. Internally,
HMC uses `log(Fs_reference)` and `log(Fs_i/Fs_reference)` with the exact
Jacobian. By default, MOASARC uses the better-conditioned
`flux_parameterization="baseline_source"` chart: it samples `Fbase=Fs+Fb`
and returns the physical `Fb=Fbase-Fs`; the likelihood is algebraically
evaluated as `Fbase + Fs*(A-1)`. The blend-prior density remains evaluated on
physical `Fb`, and the affine chart Jacobian is included exactly once. The
explicit `flux_parameterization="independent"` value remains only as a
compatibility escape hatch. The removed `flux=` option and `flux_all` shortcut
are rejected explicitly.

`student_t` and `gp` are reserved joint-posterior families. Their numerical
implementations are not migrated yet and currently fail explicitly. GP kernel
selection already belongs at the stable entry point:

```python
model.likelihood("gp", kernel="sho")
```

## Event, microlensing model, and Bayesian model

`Event` owns observed datasets and event metadata such as sky position. The
`MicrolensModel` owns the physical curve calculation and its complete
physical configuration. Lens/source choices and higher-order effect switches
stay together, following the LCBINT-style `lens="..."`, `source="..."` API:

```python
microlensing = moasarc.MicrolensModel(
    lens="binary",
    source="single",
    parallax=True,
    terrestrial=True,
    orbital_motion="circular",
    xallarap="circular_elements",
    t_ref=t_ref,
)
model = moasarc.BayesModel(event=event, microlensing=microlensing)
```

`microlensing=` is required on every `BayesModel`; there is no implicit static
model. This keeps the lens/source and higher-order choices visible at the
Bayesian-model boundary. The batch adapters support binary-lens/single-source
annual/ground/space parallax, circular/Kepler lens orbits and all four declared
xallarap modes. MOASARC prepares observer geometry and differentiates the
physical trajectory; the engines only compute magnification and its geometry
Jacobian. Unsupported lens/source combinations and higher effects with legacy
execution raise explicitly instead of silently dropping an effect.

For a parallax event observed from one spacecraft, the default
`reference_observer="auto"` defines `t0, u0, tE, alpha, piEN, piEE` in
that spacecraft's tangent frame at the fixed `t_ref`. This applies to Roman
data with a spacecraft `Site`, including multiple filters sharing the same
ephemeris. Ground-only and mixed-observer datasets default to Earth. Set
`reference_observer="earth"` to read an existing Earth-frame solution, or
pass a spacecraft `Site` to select a common reference for a mixed event.
Priors, initial values and physical draws all use the selected frame.
`rebase_parallax_reference(..., from_observer=..., to_observer=...)`
transports a physical solution between them; use `None` for Earth. A prior
declared with identical numerical bounds in different frames can represent
different physical information.

The effect coefficients themselves remain Bayesian parameters declared with
`model.prior(...)`; the physical model only defines how they are interpreted.
Supply every active coefficient, plus `Event.sky` and fixed observation times
for parallax. See [the geometry boundary and parameter table](docs/ecosystem/geometry-bridge.md)
for units, preparation, cache lifetime and remaining limitations. Engine choice
is still just `engine="vbm"` or `engine="lcbinint"`; no user cache management is
needed. Prepared parallax supports physical-parameter derivatives, not time or
ephemeris derivatives.

The microlensing model can be used through the Bayesian model before any
likelihood is configured:

```python
prediction = model.predict(values)["MOA"]
prediction.magnification
prediction.flux
```

`BayesModel` is the Bayesian model builder: it combines the event,
microlensing model, physical parameters and priors, photometric assumptions,
likelihood, guards, and conditional Bayesian relations such as `theta_star`. HMC
compilation happens only after those pieces have been assembled. A theta-star
relation samples the positive `theta_star` value and evaluates
`p(theta_star | source_flux)`; it is not an independent user prior:

```python
model.photometry(reference="MOA_Red")

theta_star = moasarc.StellarModel.surface_brightness(
    # This callback stays user-defined because filters, calibration, and
    # red/dereddening are dataset-specific.
    calibrate_and_deredden,
)
model.theta_star(theta_star)

model.likelihood("gaussian")
```

`StellarModel` is a library of source-star model builders, not a component
passed to `BayesModel`. Its `surface_brightness(...)` helper returns an ordinary
callable: the supplied callback receives a dictionary keyed by the exact
light-curve dataset names and returns the dereddened `(V-I, I)` pair. Fully
custom source-star functions can still be registered directly with
`@model.theta_star`. The lower-level
`StellarModel.surface_brightness_relation` helper only
knows the dereddened colour and magnitude; it does not guess an event, filter,
or extinction correction.

Source-flux and residual-noise components are internal implementation details;
normal users attach photometry through `model.photometry(reference=...)`.

## Parameterization

### Static binary lens with optional parallax

For a finite-source binary lens and a single source, opt in to the common
physical priors with one call. Pass the time interval in the same units and
time origin as the event photometry. Choose it independently of the fitted
peak. The following example uses the full observing window.

```python
model = moasarc.BayesModel(event=event, microlensing=moasarc.MicrolensModel())
model.binary_lens_priors(t0=(min(d.time.min() for d in event),
                             max(d.time.max() for d in event)))
model.likelihood("profile")
result = model.inference.nuts(initialization="auto", init_param=best_fit)
```

| Physical parameter | Prior | Default bounds |
| --- | --- | --- |
| `t0` | Uniform | Required observation-time interval |
| `tE` | Log-uniform | 0.3–250 days |
| `q` | Log-uniform | 0.0001–0.1 |
| `rho` | Log-uniform | 0.0001–0.1 |
| `u0` | Uniform | −1 to 1 |
| `s` | Uniform | 0.5–2 |
| `alpha` | Uniform | −π to π radians |
| Parallax amplitude and angle (when enabled) | Uniform amplitude, isotropic angle | Amplitude 0–2 |

The optional bounds for `tE`, `q`, `rho`, `u0` and `s` are keyword pairs
in physical units. For parallax, construct `MicrolensModel(parallax=True,
t_ref=reference_epoch)` with the event sky position and observer information.
The same prior call then declares both physical parallax components using
the Gaussian radial coordinates described below. Use individual `prior`
declarations for other prior families or the existing
`uniform_parallax_amplitude` method for a different amplitude interval.

Use the candidate fit as the starting point for NUTS or Fisher–Laplace.
Gaussian SVI can start from that Fisher–Laplace result. All three use the
declared physical priors. For static fits with symmetric bounds the
reflection `(u0, alpha) → (−u0, −alpha)` gives an equivalent light curve.
For parallax fits, initialize plausible branches separately and inspect their
diagnostics. The number of chains started on each branch does not measure its
posterior probability.

The RMDC26-319738 static benchmark used this log-uniform `rho` prior.
The RMDC26-321529 parallax benchmark used a linear-uniform `rho`; its
sampling diagnostics apply to that earlier choice.

### Sampler coordinates

Scalar coordinates are automatic:

| Physical prior | Internal HMC coordinate |
| --- | --- |
| `Normal` | centered and scaled real coordinate |
| `Uniform` | unconstrained logit coordinate |
| `LogUniform` | log-domain bounded logit coordinate |
| `LogFlat` | unconstrained log coordinate |
| `Flat` | identity coordinate |

Joint source fluxes form one coupled block: the reference source flux is sampled
in log space and every other source flux is represented by its log ratio to that
reference. Physical priors and output samples remain attached to the individual
`Fs_<dataset>` values.

Declare a uniform parallax amplitude and isotropic position angle with one call.

```python
model.uniform_parallax_amplitude()
```

The default amplitude range is `[0, 2]`. MOASARC samples two standard-normal
coordinates with the `gaussian_radial` chart and maps their radius to
`piE = upper * (-expm1(-dot(z,z)/2))`. The combined log prior and Jacobian
have a finite analytic value and gradient at zero. Initial values and saved
draws use the physical north/east components. Pass `upper=...` to choose a
different maximum.

For the historical MB21333 prior, `model.uniform_parallax_amplitude(1e-4, 2)`
preserves its positive lower cutoff and selects the `radial_square` chart.
An explicit `parallax="direct"` retains the declared physical prior.

Coupled parallax charts are selected through a small supported option set:

```python
config = moasarc.hmc.NUTSConfig(
    parameterization=moasarc.ParameterizationConfig(
        parallax="auto",       # auto, direct, gaussian_radial, radial_square, lb_logpolar, lb_conditional
        orbit="auto",          # q is reserved for the next migration slice
    )
)
result = model.nuts(config=config)
```

An optional `NUTSConfig.inverse_mass_matrix` supplies an initial NumPyro
inverse mass matrix in the compiled sampler-coordinate order. A one-dimensional
array is diagonal; a dense array requires `dense_mass=True`. MOASARC validates
the dimension and positive definiteness at the NUTS boundary. Set
`adapt_mass_matrix=False` only when the supplied metric is deliberately fixed;
otherwise it is used as the warmup initial metric and can be adapted.

An optional `NUTSConfig.fisher_metric` estimates an initial local metric at the
actual HMC starting point. The estimate is the regularized observed posterior
information, `-Hessian(log_density)`, in sampler coordinates; it includes the
declared prior and sampler Jacobian and is not an expected per-observation
Fisher estimate. If a backend has no second-order AD rule, `derivative_method`
`"auto"` falls back to central finite differences of the supported first
gradient, recording the method and step in the metadata. Negative or weak
eigenvalues are clipped to a documented positive interval. Use
`moasarc.estimate_fisher_covariance(target)` when the estimate must be
inspected or persisted explicitly. The resulting initial metric and
eigenspectrum are stored in `result.adaptation["initial_metric"]`. The option
is off by default and does not change the target or its Jacobian.

For high-dimensional photometric targets, `NUTSConfig.potential_evaluation`
defaults to `"callback"`. This evaluates NumPyro's potential through the
already compiled `CompiledTarget.value_and_grad` and keeps the large likelihood
outside the dynamic NUTS compilation graph. The callback returns the exact
target value and gradient; it is not a finite-difference approximation. The
previous inlined path remains available as `potential_evaluation="inline"` for
compatibility benchmarks. The callback path uses reverse-mode gradients and is
best paired with the default sequential chain method.

The independent MB21333 velocity-direction orbit chart is available as
`orbit="velocity_stereographic"`; see the
[chart contract](docs/ecosystem/velocity-stereographic-chart.md) for its
`(DS_raw, z_v1, z_v2)` order, old-ratio boundary, and Jacobian convention.
The existing `q` chart remains reserved and is not replaced.

For circular-orbit integrations, `moasarc.CircularOrbitPhysicalAdapter` maps
the old chart block plus the seven-coordinate lens `theta`, a realized
`theta_star`, and parallax to physical
`(g1,g2,g3)` and GAPMOE's ordered light-curve interface. It records the
event-side DS raw calibration and adds only the chart/gamma coordinate terms;
GAPMOE remains responsible for its LC-to-physical Jacobian.

With `parallax="auto"`, moasarc can run a direct pilot, detect a ring-like
posterior, fit the event-local periodic `m(phi)` / `s(phi)` model, and rerun
production NUTS in the `lb_conditional` chart.  The ICRS north/east to Galactic
longitude/latitude tangent transform is derived from `Event.sky`.

`BayesModel.reparam()` and per-parameter `transform=` are intentionally
removed.

## Current migration stage

The integration branch contains the HMC compiler, automatic scalar support charts,
MB21333-compatible parallax charts, gradient checks, NumPyro execution,
diagnostics, divergence-triggered retries, finite-source magnification,
Gaussian multi-dataset photometry, and the Galactic-prior model hook. The
batch adapters now connect MOASARC-owned higher-order binary-lens/single-source
geometry to both engines. Other lens/source multiplicities, source-magnified
common SHO-GP and the concrete GAPMOE provider remain separate slices.

The public API, engine ownership and integration-branch policy are summarized in
[repository-organization.md](docs/ecosystem/repository-organization.md).

The complete pre-refresh implementation is preserved on the
`legacy-pre-hmc-refresh` branch.

## Compatibility packages

Two self-contained packages retain the other model conventions and their history:

- [Kepler/GP oracle](compat/kepler-oracle/README.md), used by the historical C++ regression fixtures.
- [LAPS/PSK](compat/laps-hybrid/README.md), with its own build and sampling entry points.

Run each compatibility package from its directory with its own Python path.
All three distributions provide the same Python import name, `moasarc`.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_hmc_core.py
```

### Native build and ABI

The current JAX implementation lives in `python/moasarc` on `main`. The
[C++ implementation](https://github.com/NunotaKansuke/pure_cpp) uses its own
sampler and can build the same LCBININT sources. For a shared local build,
enable `LCBININT_BUILD_PYTHON` and `LCBININT_ENABLE_JAX_FFI` in the LCBININT
checkout. The experiment batch ABI tested with both implementations comes from
`experiment/algebraic_boundary` at `eaace99a`. It supports per-epoch separation,
uniform or linear limb darkening, and a fixed point/finite mask. It returns
convergence and support flags. Numerical gradient-error estimates are unavailable
on this ABI. The JAX batch and C++ direct interfaces use the upstream native
routing defaults. The experiment Python LightCurve also offers the fixed-angle
chart and defaults to it for COM/VBM binaries. MOASARC continues to compute
its own observer trajectory with linear ephemeris interpolation. Standalone
LCBININT LightCurve uses Hermite interpolation on the experiment branch.
The older integration ABI remains supported.
