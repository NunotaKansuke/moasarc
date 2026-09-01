# Roman binary-lens GULLS fixture

Generated with GULLS `gullsBozzaOM.x` on the Roman GBTDS F146 reference
cadence, detector, throughput, weather profile, and crowded-field photometry.
`roman_gbtds_f146_fixture.observatory` keeps the reference six-field cadence
but uses the physical WFI footprint, so this field-0 event is sampled once per
field cycle (12.1 minutes) rather than at every field's exposure.
The fixture contains F146, F087, and F213; F087/F213 use the reference
six-hour colour cadence.
The direct event in `event.csv` has a planetary binary lens (`q=0.001`,
`s(t0)=1.0583`), finite source, non-zero annual parallax (`piEN=0.12`,
`piEE=-0.08`), and elliptic Keplerian lens orbital motion.  `t0_day` is relative to
GULLS's `SIMULATION_ZERO_TIME`; photometry rows include their JD in column 10.
Its orbital motion is now elliptic Kepler motion in the canonical
VBMicrolensing `BinaryLightCurveKepler` state convention: `w1`, `w2`, `w3`,
`sz/s`, and `a/r` are in `event.csv` and `physical_truth.json`.  GULLS uses
the VBM state-to-`s(t), psi(t)` transform before its finite-source,
band-specific VBB magnification calculation.
`physical_truth.json` is the authoritative physical truth table.  In
particular, it closes the finite-source relation from the catalogue source
radius: `theta_star=0.000252352244 mas` and
`rho=theta_star/thetaE=0.000841174147`.  It also derives the host mass and
lens distance from `thetaE`, `piE`, and source distance, then uses those
physical values for the planet's Keplerian orbit.  The GULLS catalogue lens
(id 2230) remains only a crowded-field photometry entry; it is not the
physical lens truth.

`roman_l2_ephemeris.csv` is the Roman observer displacement used for fitting:
the GULLS `earthl2 + jwst` position relative to the Earth barycentre, encoded
as `JD, RA_deg, Dec_deg, distance_AU` for `moasarc.Site("space", table)` (and
thus VBM/lcbinint's satellite-table convention).  This table is deliberately
paired with the absolute-JD photometry column (column 10).  For a parallax
fit, set `t0` and `Microlensing(t_ref=...)` to
`physical_truth.json`'s `vbm_fit_t0_jd`, not the relative `t0_day` in the
GULLS event header.

For example, the parallax-enabled model is constructed with the table passed
per dataset (so multiple observatories can have different sites):

```python
ephemeris = np.loadtxt("roman_l2_ephemeris.csv", delimiter=",", comments="#")
t0 = truth["vbm_binary_light_curve_kepler"]["vbm_fit_t0_jd"]
event = moasarc.Event(sky=moasarc.SkyCoord(267.3428729, -29.9132437))
event.add(moasarc.LightCurveData(
    jd, flux, flux_err, name="F146",
    site=moasarc.Site("space", ephemeris),
    limb_darkening=moasarc.LimbDarkening.linear(0.407200474),
))
model = moasarc.Model("lcbinint", event=event,
    physics=moasarc.Microlensing(parallax=True, orbital_motion="kepler", t_ref=t0))
```

The Kepler fields accepted by the model are `g1`, `g2`, `g3`, `lom_szs`, and
`lom_ar`; these correspond respectively to VBM's `w1`, `w2`, `w3`, `sz/s`,
and `a/r` in the truth table.
The source is the GULLS catalogue star 1162 (`Teff=4117.7 K`, `log g=4.753`,
`[Fe/H]=0`).  Its band-specific conventional linear limb-darkening
coefficients were fitted to MPS-ATLAS intensity profiles, integrated through
the exact SCA01 Roman throughput curves used by GULLS: F087 `u=0.511650621`,
F146 `u=0.407200474`, and F213 `u=0.321603086`.  The `obs0/1/2` columns map
to F146/F087/F213 in the observatory list. GULLS stores these in a legacy
member named `gamma`, but passes the values to VBB as the conventional linear
coefficient.
The generated fixture is
`roman_binary_orbit/roman_binary_orbit_0_0_9001.det.lc` (9,145 epochs: 8,569
F146, 288 F087, and 288 F213).

To reproduce, run from `../gulls`:

```bash
GULLS_BASE_DIR=/rogue1_8/nunota/gulls/ \
  /rogue1_8/nunota/gulls/bin/gullsBozzaOM.x \
  -i /rogue1_8/nunota/moasarc/tests/data/roman_binary_orbit_gulls/gulls_roman_binary_orbit.prm \
  -s 0 -f 0
```
