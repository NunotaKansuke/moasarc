# Roman physical caustic fixture

This is a physically closed, Roman-cadence binary-lens fixture intended for
testing moasarc's finite-source, parallax, and Kepler-orbit paths.  It uses
GULLS for the actual 72-day Roman cadence, blends, detector uncertainties, and
a fixed noise realization, then replaces GULLS's direct-event signal with the
canonical limb-darkened `VBMicrolensing.BinaryLightCurveKepler` prediction.

The source is real GULLS/genstars catalogue star 1225: `DS=8.1488 kpc`,
`R*=1.58693 Rsun`, `Teff=5837.5 K`.  The imposed physical lens has
`Mtot=0.5 Msun`, `DL=6.472073741 kpc`, and `mu_rel=5 mas/yr`, giving
`thetaE=0.35978005 mas`, `tE=26.28193 d`, and `rho=0.00251723`.
The companion has `q=1e-3` (`166.31 Mearth`) and uses the explicitly stated
Kepler orbit in `physical_truth.json`.  The chosen `s=0.92`, `u0=0.032`, and
`alpha=0 deg` trajectory crosses a close-planet planetary caustic about five
days after the primary event peak.

`physical_truth.json` is authoritative.  VBM parameters use natural logs and
reduced JD (`JD-2450000`); the full-JD `t0` is 2461662.0.  Bands / observatory
indices are F146/F087/F213.  The stored truth calculation uses `VBM.Tol=1e-6`
to make a repeat evaluation stable below `5e-11` normalized flux.

Reproduce the product from the GULLS checkout:

```bash
GULLS_BASE_DIR=/rogue1_8/nunota/gulls/ \
  /rogue1_8/nunota/gulls/bin/gullsBozzaOM.x \
  -i /rogue1_8/nunota/moasarc/tests/data/roman_caustic_physical_gulls/gulls_roman_caustic_physical.prm \
  -s 0 -f 0
cd /rogue1_8/nunota/moasarc/tests/data/roman_caustic_physical_gulls
python regenerate_vbm_truth.py
MPLBACKEND=Agg python plot_lightcurve.py
```
