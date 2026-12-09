# MOASARC

**Microlens Optimization and Sampling Architecture**

MOASARC brings LCBININT’s binary-lens magnification and GAPMOE’s Galactic priors into one ecosystem for differentiable microlensing inference. Give MOASARC a candidate light-curve solution. It initializes NumPyro’s Hamiltonian Monte Carlo sampler (NUTS) and fits multiband photometry, lens mass and distance jointly. The same model supports optimization, Fisher–Laplace approximation and stochastic variational inference (SVI). [LCBININT](https://github.com/NunotaKansuke/lcbinint) · [GAPMOE](https://github.com/NunotaKansuke/gapmoe)

## Roman examples

| Executed notebook | Analysis |
| --- | --- |
| [RMDC 334943](examples/RMDC_334943.ipynb) | Fit a static binary lens to one season of F146 photometry. |
| [RMDC 321529](examples/RMDC_321529.ipynb) | Fit parallax to three seasons of F087 and F146 photometry, first with a uniform parallax amplitude prior, then with the GAPMOE Galactic prior. |

Each notebook includes the fitted light curve, corner plots, injected values, sampling diagnostics and measured runtime. [RMDC26 data guide](https://rges-pit.org/data-challenge/data/) · [Dataset DOI](https://doi.org/10.57967/hf/10718) · [Bundled data and provenance](examples/data/README.md)

## Installation

From this checkout, use Python 3.10 or later with a C++17 compiler, CMake and the GSL development libraries. [LCBININT build instructions](https://github.com/NunotaKansuke/lcbinint/blob/4fa626d36f56934d55469b559eb779b937489a67/README.md#developer-install)

```sh
python -m pip install '.[diagnostics]' jupyterlab corner
python -m pip install 'lcbinint @ git+https://github.com/NunotaKansuke/lcbinint.git@4fa626d36f56934d55469b559eb779b937489a67'
```

Open the notebooks from `examples/`. The parallax notebook includes the additional GAPMOE setup for its Galactic fit.

[Modeling reference](docs/modeling.md) · [Source-star models](docs/research/source-star-model.md) · [Architecture](docs/architecture.md)
