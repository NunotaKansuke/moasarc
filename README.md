# moasarc

moasarc is an HMC-first microlensing model builder.  Users declare physical
parameters, priors, observations, and differentiable model terms.  moasarc
chooses supported sampler coordinates, includes their exact Jacobians, and
runs NumPyro NUTS.

The project is being rebuilt around one rule: sampler parameterization is a
property of the model implementation, not an arbitrary callback in user code.

```python
import jax.numpy as jnp
import moasarc

model = moasarc.Model()
model.param("t0", moasarc.Normal(9488.0, 20.0))
model.param("tE", moasarc.LogUniform(1.0, 1000.0))
model.param("u0", moasarc.Normal(0.0, 1.0))

@model.likelihood
def likelihood(t0, tE, u0):
    # Any pure JAX log-likelihood can be used while the differentiable
    # microlensing components are migrated into the new core.
    return -0.5 * ((t0 - 9488.2) / 0.1) ** 2

result = model.nuts(
    num_warmup=1000,
    num_samples=1000,
    num_chains=4,
)

physical_samples = result.samples
```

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

The new branch currently contains the HMC compiler, automatic scalar support
charts, MB21333-compatible parallax charts, gradient checks, NumPyro execution,
diagnostics, and divergence-triggered retries.  Differentiable finite-source
magnification, the circular-LOM `q` chart, source-magnified SHO-GP, and GAPMOE
integration are the next migration slices.

The complete pre-refresh implementation is preserved on the
`legacy-pre-hmc-refresh` branch.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_hmc_core.py
```
