# Angular source radius from photometry

GAPMOE owns the stellar relations, weighted grids, radius densities, and Roman isochrone table. MOASARC exposes those objects and connects them to sampled source fluxes.

Use calibrated, dereddened **source** magnitudes. Specify the color bands, reference magnitude and relation explicitly.

```python
from moasarc import StellarModel, theta_star_from_cmd

vi = StellarModel.surface_brightness()
r = theta_star_from_cmd(1.0, 15.0, bands=("V", "I"), relation=vi)  # (V-I)_0, I_0
print(r.median_mas, r.std_mas, r.p16_mas, r.p84_mas)
```

For `bands=(A, B)`, pass color A−B and magnitude B. The V/I relation includes intrinsic scatter and returns angular **radius** in mas. To propagate measurement errors, pass the covariance of (A−B, B) in mag² as `cmd_covariance`. When the original band errors are independent, the off-diagonal term is minus the variance in B.

## Stellar grids and joint fits

Use the same band order and magnitude system for the data and grid. In this example, `zp` converts flux to magnitude and `A` is the extinction in each band. Supply the template absolute magnitudes, radii, row probability masses and model covariance.

```python
import jax.numpy as jnp
from moasarc.source_star import StellarModel, log_radius_density

def source_mags(fs):
    return jnp.stack([zp[b] - 2.5 * jnp.log10(fs[b]) - A[b] for b in bands])

relation = StellarModel.isochrone(
    source_mags, bands=bands, absolute_magnitudes=absolute_mags, radius_rsun=radii,
    weights=row_probability_masses, magnitude_covariance=model_cov_mag2,
)
density = log_radius_density(relation, jnp.log(theta_mas), fitted_source_flux)
model.theta_star(relation)
```

The grid relation is a conditional density in the natural logarithm of angular radius in mas. Each template contributes a radius estimate, weighted by its color likelihood and population weight. For an irregular grid, include cell widths in the row probability masses. In a joint fit the light-curve likelihood propagates source-flux uncertainty. For a separate analysis, average the conditional densities over paired flux draws with `marginal_log_radius_density`.

## Roman photometry

`moasarc.source_star.ROMAN_ISOCHRONE_TABLE` supplies Padova CMD 3.9 Roman2024 absolute Vega magnitudes for eight WFI bands and stellar radii. For an F087/F146 grid, pass dereddened F087−F146 and F146 to `theta_star_from_cmd` with `bands=("F087", "F146")` and the grid relation. For source flux in µJy, compute `m_AB = 2.5 * log10(3631e6 / Fs)` and subtract `ROMAN_AB_MINUS_VEGA[band]` and the band extinction to obtain the dereddened Vega magnitude.

The table uses PARSEC v1.2S and COLIBRI at zero extinction. The bundled AB–Vega offsets use the mean effective area across the 18 detectors and the CALSPEC Vega spectrum. Use the calibration of the data product for observed photometry. [Padova photometric systems](https://stev.oapd.inaf.it/cmd_3.8/photsys.html) · [Roman effective areas](https://github.com/RomanSpaceTelescope/roman-technical-information/tree/14a9b0c98b0da723d0f2e4c6277956183c1fdd06/roman_technical_information/data/WideFieldInstrument/Imaging/EffectiveAreas) · [CALSPEC Vega spectrum](https://ssb.stsci.edu/trds/calspec/alpha_lyr_stis_010.fits)

## Joint Galactic source inference

Build the stellar population once in GAPMOE. Each component supplies an isochrone grid of absolute magnitudes, stellar radii and row probability masses. The intrinsic widths below are in reference magnitude, colour and natural log radius.

```python
stars = gapmoe.StellarModel.population(
    grids, bands=("V", "I"), cmd_sigma=(sigma_I, sigma_VI),
    log_radius_sigma=sigma_ln_R,
)
galaxy = gapmoe.Model(
    gapmoe.ParamType(parallax=True, distance="sample"),
    l=l_deg, b=b_deg, source=stars, backend=backend, extinction=extinction_at_rc,
)
prior = galaxy.moasarc_prior(calibrations=calibrations, context={"vEarth": v_earth})
model.photometry(reference="surveyI")
model.galactic_prior(prior, source_from_provider=True)
```

Map each band to its apparent-magnitude calibration, for example `gapmoe.MagnitudeCalibration("Fs_surveyI", zp_I)` for the I band. GAPMOE evaluates the joint flux and angular-radius density at each source distance. MOASARC registers the two calibrated source fluxes and the sampled angular radius. Configure blend fluxes, noise and the light-curve likelihood as usual.


### Choose the source photometry when attaching a galaxy

A GAPMOE histogram prepared with two source bands already contains its galaxy's
CMD and radius moments. Open it once and pass the GAPMOE Model to the inference
declaration after configuring photometry:

```python
model.galactic_prior(
    galaxy,
    source_photometry="conditional",
    calibrations=calibrations,
    source_context={"vEarth": v_earth},
    source_from_provider=True,
)
```

The default for a GAPMOE Model is `conditional`. Use it to condition on colour and brightness and give each sampled
source flux its own proper prior. Use `joint_cmd` to assign the population CMD
prior to the two fluxes. With `source_from_provider=True`, the population also
supplies the conditional angular-radius density. In joint mode this call
registers the two flux supports as well. To use an empirical surface-brightness
relation, set `source_from_provider=False` and configure `model.theta_star(relation)`.
In that case register `CmdFluxSupport()` for each flux in joint mode.

For a Roman WFI pair, prepare the GAPMOE histogram with
`source_bands=("F087mag", "F146mag")`. Its CMD and conditional stellar radii
come from the genulens Roman2024 Vega grid. For observed fluxes in µJy,
`MagnitudeCalibration.roman_microjy("F146mag", "Fs_F146")` applies the
F146 AB-to-Vega offset. For datasets in instrument flux units use their
measured Vega zero points, as in the RMDC notebook. Set band extinction on
the GAPMOE Model and pass the calibrations to `galactic_prior`.
