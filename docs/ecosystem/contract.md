# Galactic prior

Attach a gapmoe provider with `model.galactic_prior(provider)`. The provider declares its required parameter names and evaluates a scalar log density from the physical values. MOASARC handles the transformation between those values and the sampler coordinates.

For a joint color–magnitude prior, supply a magnitude calibration for each source flux and use `CmdFluxSupport` for those fluxes. Assign the angular-radius density to one component. The Roman example uses a separate stellar relation for radius and a gapmoe histogram for the Galactic and source-population density. [Executed two-band example](../../examples/RMDC_321529.ipynb) · [Provider interface](../../python/moasarc/galactic.py)
