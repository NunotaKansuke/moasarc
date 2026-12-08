# MOASARC

Fit binary microlensing light curves with JAX and NumPyro NUTS. Supply the
photometry, priors in physical units, and a candidate solution. MOASARC
prepares local sampler coordinates and returns draws in physical parameters.
Optional source-star and Galactic models connect multiband fluxes to angular
source radius, lens mass, and distance.

## Installation

From this checkout, with Python 3.10 or later:

```sh
python -m pip install '.[diagnostics]'
```

The static and parallax example below uses the public LCBININT backend.
Install a C++17 compiler, CMake and the GSL development libraries, then build
the Python bindings with JAX FFI. Set `GSL_ROOT` if GSL is in a custom prefix.

```sh
python -m pip install 'lcbinint @ git+https://github.com/NunotaKansuke/lcbinint.git@4fa626d36f56934d55469b559eb779b937489a67'
```

The separate two-engine example requires access to autodiff-vbm as well.
Enable JAX float64 before constructing a photometric model.
[LCBININT build instructions](https://github.com/NunotaKansuke/lcbinint/blob/4fa626d36f56934d55469b559eb779b937489a67/README.md#developer-install)

## Fit a static or parallax solution

The [binary photometry example](examples/binary_photometry.py) uses fixed
measurement errors and fits the linear source and blend fluxes at each trial
lens geometry. It declares every prior, including log-uniform timescale, mass
ratio and source radius. The bounds are choices for this example.

From the repository root, with a three-column file of time (days), flux and
one-sigma flux error, and a physical starting solution:

```python
import jax
import numpy as np
import moasarc as m
from examples.binary_photometry import fit

jax.config.update("jax_enable_x64", True)
t, flux, error = np.loadtxt("photometry.txt", unpack=True)
event = m.Event().add(m.LightCurveData(t, flux, error, name="I"))
candidate = dict(t0=9481.6, u0=0.53, tE=17.8, alpha=0.3,
                 s=1.2, q=0.005, rho=0.001)
result = fit(event, candidate)
samples = result.samples
print(result.divergences, result.diagnostics["cadence"])
```

For parallax, supply the event sky coordinates, observer and reference epoch.
A Roman spacecraft table contains full JD, geocentric RA and Dec in degrees,
and geocentric distance in AU. For photometry in JD − 2450000, use the same
offset for the candidate epoch and reference epoch. For a single spacecraft,
the default trajectory parameters refer to that observer.

```python
roman = m.Site("space", np.loadtxt("roman_ephemeris.txt"))
event = m.Event(sky=m.SkyCoord(ra_deg, dec_deg))
event.add(m.LightCurveData(t, flux, error, name="F146", site=roman))
result = fit(event, dict(candidate, piEN=0.03, piEE=0.16), t_ref=candidate["t0"])
```

The example samples both parallax components with a uniform amplitude on
[0, 2] and isotropic angle. Start other plausible solutions separately.
NUTS selects interpolation nodes for supported light curves and corrects
proposals against all observations. Inspect the correction acceptance,
divergences, and parameter-specific effective sample sizes for each solution.

## Roman example in physical parameters

For the positive-impact-parameter solution of simulated RMDC 321529, a joint
Roman F146/F087 fit sampled the source and blend fluxes, used an isochrone
source-radius relation and applied the GAPMOE Galactic prior during NUTS.
This analysis used direct parallax components. The table gives medians and
16th–84th percentiles for one chain with 500 warmup and 4,000 retained draws
per fit on one CPU core.

| Observations | North parallax | Lens mass (solar masses) | NUTS time | Mass bulk ESS | Divergences |
| --- | --- | --- | --- | ---: | ---: |
| Peak season (7,944) | 0.096 [0.065, 0.125] | 0.445 [0.367, 0.572] | 10 min 12 s | 2,435 | 0 |
| Three seasons (23,826) | 0.036 [0.020, 0.052] | 0.486 [0.424, 0.582] | 16 min 25 s | 3,046 | 1 |

The adjacent seasons narrowed the north parallax interval and shifted its
median. The three-season fit used 2,347 proposal nodes and accepted 99.9% of
full-data corrections. These timings cover initialization, warmup and draws
for this local solution.

## Further reading

- [Modeling reference](docs/modeling.md) — inference, engines, flux likelihoods, parallax and orbit coordinates.
- [Source-star models](docs/research/source-star-model.md) — band calibration, empirical angular radii and Roman isochrones.
- [Runnable two-band example](examples/api_pipeline.py) — predictions and a compiled posterior gradient.
- [Architecture](docs/architecture.md) and [Galactic provider contract](docs/ecosystem/contract.md).
- Historical [Kepler/GP](compat/kepler-oracle/README.md) and [LAPS/PSK](compat/laps-hybrid/README.md) packages have separate installation instructions.
