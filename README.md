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
model = moasarc.Model(data=data, engine="auto")
model.param("t0", moasarc.Normal(9488.0, 20.0))
model.param("tE", moasarc.LogUniform(1.0, 1000.0))
model.param("u0", moasarc.Normal(0.0, 1.0))
model.param("alpha", moasarc.Uniform(-3.1416, 3.1416))
model.param("s", moasarc.LogUniform(0.1, 10.0))
model.param("q", moasarc.LogUniform(1e-5, 1.0))
model.param("rho", moasarc.LogUniform(1e-5, 0.1))
model.param("flux_all", moasarc.Normal(1.0, 10.0))
model.likelihood("gaussian", flux="sample")

result = model.nuts(
    num_warmup=1000,
    num_samples=1000,
    num_chains=4,
)

physical_samples = result.samples
```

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

`flux="sample"` uses `Fs_<dataset>` and `Fb_<dataset>`. `flux="fit"` performs a
weighted linear solve at each evaluation, while `flux="marginalize"`
integrates those two coefficients under a flat improper prior.

## Parameterization

Scalar coordinates are automatic:

| Physical prior | Internal HMC coordinate |
| --- | --- |
| `Normal` | centered and scaled real coordinate |
| `Uniform` | unconstrained logit coordinate |
| `LogUniform` | log-domain bounded logit coordinate |
| `LogFlat` | unconstrained log coordinate |
| `Flat` | identity coordinate |

Coupled parallax charts are selected through a small supported option set:

```python
config = moasarc.NUTSConfig(
    parameterization=moasarc.ParameterizationConfig(
        parallax="auto",       # auto, direct, lb_logpolar, lb_conditional
        orbit="auto",          # q is reserved for the next migration slice
    )
)
result = moasarc.NUTS(model, config).run()
```

With `parallax="auto"`, moasarc can run a direct pilot, detect a ring-like
posterior, fit the event-local periodic `m(phi)` / `s(phi)` model, and rerun
production NUTS in the `lb_conditional` chart.  The ICRS north/east to Galactic
longitude/latitude tangent transform is derived from `Event.sky`.

`Model.reparam()` and per-parameter `transform=` are intentionally removed.

## Current migration stage

The new branch contains the HMC compiler, automatic scalar support charts,
MB21333-compatible parallax charts, gradient checks, NumPyro execution,
diagnostics, divergence-triggered retries, finite-source magnification, and
Gaussian multi-dataset photometry. The current engine adapters intentionally
start with static binary-lens/single-source curves. Annual parallax,
circular-LOM, source-magnified common SHO-GP, and GAPMOE are the next slices.

The complete pre-refresh implementation is preserved on the
`legacy-pre-hmc-refresh` branch.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_hmc_core.py
```
