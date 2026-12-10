# Galactic prior

Attach a gapmoe provider with `model.galactic_prior(provider)`. The provider declares its required parameter names and evaluates a scalar log density from the physical values. moasarc handles the transformation between those values and the sampler coordinates.

For a joint stellar prior, call `model.photometry(...)` and then `model.galactic_prior(provider, source_from_provider=True)`. gapmoe supplies the joint density and moasarc registers the sampled source quantities. [Two-band setup](../research/source-star-model.md#joint-galactic-source-inference) The Roman example uses a gapmoe histogram for the Galactic density and a component-resolved colour–magnitude table for the joint source-flux and angular-radius prior. [Executed two-band example](../../examples/RMDC_321529.ipynb) · [Provider interface](../../python/moasarc/galactic.py)
