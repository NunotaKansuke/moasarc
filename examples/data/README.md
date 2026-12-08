# RMDC26 photometry

These small excerpts come from the Roman Galactic Exoplanet Survey Project Infrastructure Team's RMDC26 Machine Learning dataset (CC0-1.0). They contain simulated Roman observations. [Data guide](https://rges-pit.org/data-challenge/data/) · [dataset DOI](https://doi.org/10.57967/hf/10718) · [source tables at the revision used](https://huggingface.co/datasets/RGES-PIT/MachineLearning/tree/a338d5bab441b5caf551d2fea9469aadfdc81ec1).

| Event ID | Filter | BJD selection | Retained points |
| --- | --- | --- | ---: |
| 319738 | F146 | 2462908 < BJD < 2462980 | 7,702 |
| 321529 | F146 | 2462728 < BJD < 2463165 | 23,104 (7,702 in the peak season) |
| 321529 | F087 | 2462908 < BJD < 2462980 | 242 |

Observations were joined to epochs by `epoch_id`, sorted by BJD and filtered for finite time and photometry, zero saturation flag and positive uncertainty. The arrays store BJD − 2450000 and flux and uncertainty in µJy. Sky position and injected parameters come from the metadata table matched by `event_id`.

The three-season and peak-season ephemerides for 321529 each retain one row per distinct epoch time within their respective window with 0.04 days of padding. The catalog Cartesian positions were rotated from ecliptic to equatorial coordinates (obliquity 23.4392911 degrees). Subtracting MOASARC's interpolated Earth position gives the geocentric direction and distance. The columns are full JD, RA (degrees), Dec (degrees) and distance (AU).

The two-band example uses [the calibration for 321529](rmdc26_321529_calibration.json). Its foreground extinction uses the median over other RMDC events within 0.01 degrees. Band offsets and extinction slopes were calibrated on nine other simulated stars, excluding 321529. These values are specific to this RMDC example. The candidate solution initializes the chains.
