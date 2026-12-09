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

## Analysis notebooks

The executed notebooks include observed light curves with fitted models, corner plots and chain diagnostics. Both use simulated Roman photometry from the RGES PIT. [RMDC26 data guide](https://rges-pit.org/data-challenge/data/) · [Dataset DOI](https://doi.org/10.57967/hf/10718) · [Bundled data and source revision](examples/data/README.md).
To rerun them, install `jupyterlab` and `corner` in the environment above
and open them from the `examples` directory. The examples run each solution with two sequential
chains, 500 warmup iterations and 500 retained draws per chain.

| Event notebook | Photometry | Fits |
| --- | --- | --- |
| [RMDC 334943](examples/RMDC_334943.ipynb) | Peak season, F146 | Static binary lens, fixed errors and profiled flux |
| [RMDC 321529](examples/RMDC_321529.ipynb) | Three seasons, F087 and F146 | Parallax with a uniform amplitude prior, then with a joint GAPMOE Galactic and source prior |

Each fit prints its elapsed wall time alongside the sampler diagnostics. The corner plots mark the catalog injections.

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
