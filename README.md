# moasarc

**Microlens Optimization and Sampling Architecture**

moasarc brings lcbinint’s binary-lens magnification and gapmoe’s Galactic priors into one ecosystem for differentiable microlensing inference. Give moasarc a candidate light-curve solution. It initializes NumPyro’s Hamiltonian Monte Carlo sampler (NUTS) and fits multiband photometry, lens mass and distance jointly. The same model supports optimization, Fisher–Laplace approximation and stochastic variational inference (SVI). [lcbinint](https://github.com/NunotaKansuke/lcbinint) · [gapmoe](https://github.com/NunotaKansuke/gapmoe)

## Roman examples

[Build a model and keep its runs](docs/model-api.md) · [Check the static RMDC model](examples/rmdc_model.py)

| Executed notebook | Analysis |
| --- | --- |
| [RMDC 334943](examples/RMDC_334943.ipynb) | Fit a static binary lens to one season of F146 photometry. |
| [RMDC 321529](examples/RMDC_321529.ipynb) | Fit parallax to three seasons of F087 and F146 photometry, first with a uniform parallax amplitude prior, then with the gapmoe Galactic prior. |

Each notebook includes the fitted light curve, corner plots, injected values, sampling diagnostics and measured runtime. [RMDC26 data guide](https://rges-pit.org/data-challenge/data/) · [Dataset DOI](https://doi.org/10.57967/hf/10718) · [Bundled data and provenance](examples/data/README.md)

## Installation

Install from this checkout with Python 3.10+, Git, a C++17 compiler, CMake and GSL development headers and libraries. Set `GSL_ROOT` if GSL is installed outside the compiler’s search path.

```sh
python -m pip install .
```

The base installation includes the pinned gapmoe stellar models used by moasarc. It builds the pinned algebraic-boundary version of lcbinint in Release mode with JAX CPU FFI. moasarc uses it by default for binary-lens photometry. [lcbinint build instructions](https://github.com/NunotaKansuke/lcbinint/blob/d21b28e6c3d6db8753b1627f9a1c173148d56575/README.md#developer-install)

Galactic inference works with the base install, which includes gapmoe and genulens. To run both notebooks, run `python -m pip install '.[diagnostics]' jupyterlab corner` and open them from the repository root or `examples/`. The sampling cells show progress, and the [parallax notebook](examples/RMDC_321529.ipynb) prepares and caches its sightline tables.

[Modeling reference](docs/modeling.md) · [Source-star models](docs/research/source-star-model.md) · [Architecture](docs/architecture.md)
