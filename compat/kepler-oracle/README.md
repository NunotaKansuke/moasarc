# moasarc

moasarc is an HMC-first microlensing model builder.  Users declare physical
parameters, priors, observations, and differentiable model terms.  moasarc
chooses supported sampler coordinates, includes their exact Jacobians, and
runs NumPyro NUTS.

The project is being rebuilt around one rule: sampler parameterization is a
property of the model implementation, not an arbitrary callback in user code.

```python
import moasarc

data = moasarc.LightCurveData(time, flux, flux_err, name="KMTA")
microlensing = moasarc.MicrolensModel(lens="binary", source="single")
model = moasarc.BayesModel(
    data=data,
    microlensing=microlensing,
    engine="auto",
)
model.prior("t0", moasarc.dist.Normal(9488.0, 20.0))
model.prior("tE", moasarc.dist.LogUniform(1.0, 1000.0))
model.prior("u0", moasarc.dist.Normal(0.0, 1.0))
model.prior("alpha", moasarc.dist.Uniform(-3.1416, 3.1416))
model.prior("s", moasarc.dist.LogUniform(0.1, 10.0))
model.prior("q", moasarc.dist.LogUniform(1e-5, 1.0))
model.prior("rho", moasarc.dist.LogUniform(1e-5, 0.1))
model.photometry(reference="KMTA")
model.likelihood("gaussian")

result = model.nuts(
    num_warmup=1000,
    num_samples=1000,
    num_chains=4,
)

physical_samples = result.samples
```

`model.prior(name, distribution)` declares a sampled physical quantity and
its prior.  The HMC support transform and any coupled parameterization are
chosen internally by moasarc.  `model.factor(...)` is reserved for an
additional joint log-density term.

`init_param` supplies optional physical starting values for one NUTS run. It
applies only to parameters declared with `model.prior(...)`; it does not fix
those parameters or change their priors. A mapping is useful for a locally
optimized non-linear reference model:

```python
result = model.nuts(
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

## Magnification engines

The public model always uses physical VBM coordinates
`t0, tE, u0, alpha, s, q, rho`. Backend details stay behind `Engine`:

| selection | behavior |
| --- | --- |
| `engine="auto"` | uniform source uses `vbm`; limb-darkened source uses `lcbinint` |
| `engine="vbm"` | force autodiff-vbm; rejects non-zero limb darkening |
| `engine="lcbinint"` | force lcbinint for uniform or limb-darkened sources |

For an `Event`, automatic selection is made independently for each dataset and
then frozen before target compilation. Inspect it with
`model.engine_diagnostics()`. `Numerics(finite_source="finite")` is the smooth
HMC default for vbm; `"adaptive"` and `"point"` are explicit alternatives.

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

The provider must expose a tuple of model-parameter names and a scalar
`log_density(values)` method.  `values` contains decoded physical parameters,
including every sampled source flux and `theta_star`, so the provider does not
need to know about HMC coordinates.  A physical model must also register
`model.photometry(reference=...)`, an explicit `@model.theta_star` relation, and the
joint `model.likelihood("gaussian")`; omitting any of these is reported at
compile time.  Ordinary profile and Gaussian models do not enter this route
unless `galactic_prior()` is called.

`profile` is the low-dimensional route: it uses the fixed data-level errors and
solves `Fs`/`Fb` by weighted linear least squares at every evaluation. It does
not add photometric parameters to the HMC target.

`gaussian` is the joint Bayesian route. Configure photometry first, including
the source-flux reference dataset, and moasarc then declares `Fs_<dataset>`
and `Fb_<dataset>` automatically with unbounded `LogFlat` and `Flat` defaults:

```python
model.photometry(reference="MOA_Red")
model.likelihood("gaussian")
```

The fixed `k`/`emin` error renormalization belongs to `LightCurveData`. In the
joint route, moasarc automatically samples an unbounded flat-in-log residual
scale `k`, represented internally by a flat prior on `log_k_<dataset>`. The
residual-noise configuration is intentionally not part of the public API yet.

The physical samples contain every `Fs_<dataset>`. Internally, HMC uses
`log(Fs_reference)` and `log(Fs_i/Fs_reference)` with the exact Jacobian. Blend fluxes are
sampled jointly as ordinary physical parameters. The removed `flux=` option
and `flux_all` shortcut are rejected explicitly.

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
    orbital_motion="circular",
    t_ref=t_ref,
)
model = moasarc.BayesModel(event=event, microlensing=microlensing)
```

The effect coefficients themselves remain Bayesian parameters declared with
`model.prior(...)`; the physical model only defines how they are interpreted.
The calculation engine can combine these settings once the corresponding
adapter is migrated. For now, the built-in engines still reject non-static
effects explicitly.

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

Coupled parallax charts are selected through a small supported option set:

```python
config = moasarc.hmc.NUTSConfig(
    parameterization=moasarc.ParameterizationConfig(
        parallax="auto",       # auto, direct, lb_logpolar, lb_conditional
        orbit="auto",          # q is reserved for the next migration slice
    )
)
result = model.nuts(config=config)
```

With `parallax="auto"`, moasarc can run a direct pilot, detect a ring-like
posterior, fit the event-local periodic `m(phi)` / `s(phi)` model, and rerun
production NUTS in the `lb_conditional` chart.  The ICRS north/east to Galactic
longitude/latitude tangent transform is derived from `Event.sky`.

`BayesModel.reparam()` and per-parameter `transform=` are intentionally
removed.

## Current migration stage

The new branch contains the HMC compiler, automatic scalar support charts,
MB21333-compatible parallax charts, gradient checks, NumPyro execution,
diagnostics, divergence-triggered retries, finite-source magnification,
Gaussian multi-dataset photometry, and the Galactic-prior model hook. The
current engine adapters intentionally start with static binary-lens/single-
source curves. Annual parallax, circular-LOM, source-magnified common SHO-GP,
and the concrete GAPMOE provider remain the next slices.

The complete pre-refresh implementation is preserved on the
`legacy-pre-hmc-refresh` branch.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_hmc_core.py
```
