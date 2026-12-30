# moasarc

**Microlens Optimization and Sampling Architecture**

moasarc brings [lcbinint](https://github.com/NunotaKansuke/lcbinint) magnification and [gapmoe](https://github.com/NunotaKansuke/gapmoe) Galactic priors into one ecosystem for differentiable microlensing inference. A single `Model` supports optimization, Fisher–Laplace approximation, Gaussian SVI and NUTS. Combine competing solutions with tempered SMC and keep the runs in a `Project`.

## Roman examples

[Build a model and keep its runs](docs/model-api.md) · [Check the static RMDC model](examples/rmdc_model.py)

| Executed notebook | Analysis |
| --- | --- |
| [RMDC 291128](examples/RMDC_291128.ipynb) | Fit a finite-source single lens and compare Fisher with NUTS. |
| [RMDC 334943](examples/RMDC_334943.ipynb) | Fit a static binary lens to one season of F146 photometry. |
| [RMDC 321529](examples/RMDC_321529.ipynb) | Fit parallax to three seasons of F087 and F146 photometry, first with a uniform parallax amplitude prior, then with the gapmoe Galactic prior. |
| [RMDC 334943 · SMC](examples/RMDC_334943_SMC.ipynb) | Fit both signs of `u0` with parallax and estimate their posterior probabilities. |

The notebooks include light curves, corner plots, diagnostics and measured runtimes. [RMDC26 data guide](https://rges-pit.org/data-challenge/data/) · [Dataset DOI](https://doi.org/10.57967/hf/10718) · [Bundled data and provenance](examples/data/README.md)

## Installation

Install from this checkout with Python 3.10+, Git, a C++17 compiler, CMake and GSL development headers and libraries. Set `GSL_ROOT` if GSL is installed outside the compiler’s search path.

```sh
python -m pip install .
```

The base installation includes the pinned gapmoe stellar models used by moasarc. It builds the pinned algebraic-boundary version of lcbinint in Release mode with JAX CPU FFI. moasarc uses it by default for single- and binary-lens photometry. [lcbinint build instructions](https://github.com/NunotaKansuke/lcbinint/blob/cd87bd28d6fb3de809d72d58c3209b5ebf2bdefb/README.md#developer-install)

Run `python -m pip install '.[diagnostics]' jupyterlab corner` for the examples. Open the notebooks from the repository root or `examples/`. The [two-band example](examples/RMDC_321529.ipynb) caches its sightline tables on first use.

[Modeling reference](docs/modeling.md) · [Source-star models](docs/research/source-star-model.md) · [Architecture](docs/architecture.md)
