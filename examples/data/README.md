# RMDC26 photometry

These small excerpts come from the Roman Galactic Exoplanet Survey Project Infrastructure Team's RMDC26 Machine Learning dataset (CC0-1.0). They contain simulated Roman observations. [Data guide](https://rges-pit.org/data-challenge/data/) · [dataset DOI](https://doi.org/10.57967/hf/10718) · [source tables at the revision used](https://huggingface.co/datasets/RGES-PIT/MachineLearning/tree/a338d5bab441b5caf551d2fea9469aadfdc81ec1).

| Event ID | Filter | BJD selection | Retained points |
| --- | --- | --- | ---: |
| 334943 | F146 | 2461812.7532105 ≤ BJD ≤ 2461883.4960591 | 7,703 |
| 321529 | F146 | 2462728 < BJD < 2463165 | 23,104 (7,702 in the peak season) |
| 321529 | F087 | 2462728 < BJD < 2463165 | 722 |

Observations were joined to epochs by `epoch_id`, sorted by BJD and filtered for finite time and photometry, zero saturation flag and positive uncertainty. The arrays store BJD − 2450000 and flux and uncertainty in µJy. Sky position and injected parameters come from the metadata table matched by `event_id`.

The three-season ephemeris for 321529 retains one row per distinct epoch time within the observing window with 0.04 days of padding. The catalog Cartesian positions were rotated from ecliptic to equatorial coordinates (obliquity 23.4392911 degrees). Subtracting moasarc's interpolated Earth position gives the geocentric direction and distance. The columns are full JD, RA (degrees), Dec (degrees) and distance (AU).

The two-band example uses [the calibration for 321529](rmdc26_321529_calibration.json). Its foreground extinction uses the median over other RMDC events within 0.01 degrees. Band offsets and extinction slopes were calibrated on nine other simulated stars, excluding 321529. These values are specific to this RMDC example. The candidate solution initializes the chains.

For 334943, the static injection uses the lens center of mass, with the trajectory angle and impact parameter expressed in the fitted convention. For 321529, the mass marker includes the host and planet.

For 321529, the bundled catalog fields `t0lens1` (BJD), `u0lens1`, `alpha` (degrees), `thetaE` (mas), and `murel_helio_delta` and `murel_helio_alpha` (north and east, mas/yr) define the trajectory markers. The bundled [321529 injection markers](rmdc26_321529_injection.json) use the binary center of mass and the Earth tangent at the fitted reference epoch. To regenerate the markers, run `python examples/rmdc_geometry.py` from the repository root. The script prints the JSON to standard output.

## Saved runs

The saved notebook outputs use two sequential chains with 500 warmup iterations and 500 retained draws per chain. Wall times on one CPU include initialization and JAX compilation. The progress bar tracks warmup and sampling.

| Event | Fit | Wall time |
| --- | --- | ---: |
| 334943 | Static binary lens | 13.31 min |
| 321529 | Uniform parallax amplitude | 26.99 min |
| 321529 | Galactic and stellar prior | 14.83 min |

The static fit approximates an event with weak parallax. Its starting point comes from a catalog-initialized local fit. The saved Galactic output uses [gapmoe `562a58c`](https://github.com/NunotaKansuke/gapmoe/commit/562a58c535afefc10aa1f2ae1c8b831381abc5a3). A separate 32-warmup, 32-draw run exercised the updated prior, which conditions relative motion on the lens and source populations.

## RMDC 321529 injection check

A separate profile-likelihood fit used the same 23,826 epochs and errors, evaluated the magnification at every observation, and fitted both band fluxes. Switching only the target flux from the catalog's noiseless `true_flux_uJy` to the measured `flux_uJy` gave:

| Quantity | Injection | Noiseless fit | Measured-flux fit |
| --- | ---: | ---: | ---: |
| $t_0$ (BJD − 2462942) | 0.519723 | 0.519592 | 0.513138 |
| $t_E$ (d) | 49.67795 | 49.67806 | 49.61517 |
| $u_0$ | −0.243234 | −0.243237 | −0.242394 |
| $\alpha$ (rad) | 1.819134 | 1.819117 | 1.820012 |
| $\lvert\pi_E\rvert$ | 0.171486 | 0.171493 | 0.181293 |
| $\pi_{E,N}$ | −0.03495 | −0.03485 | −0.07138 |
| $\pi_{E,E}$ | 0.16789 | 0.16791 | 0.16665 |
| $s$ | 0.944700 | 0.944697 | 0.945282 |
| $q$ | 0.00562960 | 0.00562948 | 0.00566147 |
| $\rho$ | 0.00072894 | 0.00073055 | 0.00080628 |

The catalog primary-lens epoch is BJD 2462942.388332. Translating the Roman trajectory to the binary center of mass gives BJD 2462942.452673; converting to the Earth tangent gives BJD 2462942.519723. The injection column is calculated independently of either flux realization. With all nine trajectory and lens parameters fixed to these markers and only the band flux coefficients fitted, the noiseless flux residuals have RMS 0.00110 in units of the quoted measurement uncertainties. We derived the direction from the catalog heliocentric proper motion, $\boldsymbol\mu_{\rm geo}=\boldsymbol\mu_{\rm hel}-\pi_{\rm rel}\mathbf v_{\oplus,\perp}/{\rm AU}$, then scaled the unit vector by the catalog $|\pi_E|$. Fixing $s,q,\rho,|\pi_E|$ to their injections and refitting the trajectory increased $\chi^2$ by 0.003 for noiseless flux and 5.06 for measured flux. The measured-flux shift is present at maximum likelihood, before applying either prior.
