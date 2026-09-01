# Roman fast binary event — Codex handoff

## One-paragraph context

This fixture is the current lightweight but physically closed Roman planetary
binary-lens test event for moasarc.  The selected geometry is `s(t0)=1.22`,
`q=1e-3`, and VBM `alpha(t0)=10.5 deg`.  It includes annual plus Roman-L2
parallax, a full VBM `BinaryLightCurveKepler` trajectory, finite-source
magnification, band-dependent linear limb darkening, blending, Roman cadence,
and GULLS detector noise.  Use the `roman_fast_binary_candidate` product; the
other `roman_fast_binary_*` directories are earlier candidates and are not the
current truth fixture.

The truth generator and engine bridge use `VBMicrolensing 5.5`.  VBM target
coordinates must be written as `RA Dec` on one line; the older two-line form
is invalid and must not be reintroduced.

## Authoritative files

- `roman_fast_binary_candidate/roman_fast_binary_candidate_0_0_9007.det.lc`
  is the photometry.  It contains 9,145 epochs: 8,569 F146, 288 F087, and 288
  F213 measurements over one 72-day Roman season.
- `physical_truth.json` is the authoritative fit-coordinate and physical
  truth.  Code should read values from this file instead of copying rounded
  numbers from this document.
- `event.csv` is the GULLS direct-event input and physical-orbit metadata.
- `truth_validation.json` records the measured moasarc chi-square, engine
  timings, VBM/lcbinint agreement, and SHA-256 product hashes.
- `roman_l2_vbm_matched_ephemeris.csv` is the ephemeris to use for direct
  VBM/lcbinint comparison and moasarc regression tests.
- `gulls_roman_fast_binary.prm`, `regenerate_vbm_truth.py`, and
  `plot_lightcurve.py` reproduce the simulation and plot.

All paths in this document are relative to this directory:
`tests/data/roman_fast_binary_gulls/`.

## Canonical VBM fit coordinates

The authoritative `BinaryLightCurveKepler` order is:

```text
log_s, log_q, u0, alpha_rad, log_rho, log_tE_days,
t0_reduced_jd, piEN, piEE, w1_per_day, w2_per_day, w3_per_day,
sz_over_s, a_over_r
```

The corresponding physical-value view is:

```text
t0              = 11662.0       # JD - 2450000; full JD 2461662.0
u0              = 0.03
tE              = 30.0 d
alpha           = 0.1832595714594046 rad = 10.5 deg
rho             = 0.0018
s(t0)           = 1.22
q               = 0.001
piEN, piEE      = 0.12, -0.08
w1, w2, w3      = 7.030743672e-6, -4.999275539e-6,
                  -4.119826095e-3 per day
sz/s, a/r       = 0.26962203, 1.1061229
```

For moasarc optimization, the 14-vector used by the integration test is:

```text
t0, u0, tE, alpha, log(rho), log(s), log(q), piEN, piEE,
g1, g2, g3, lom_szs, lom_ar
```

Here `g1,g2,g3` are the VBM `w1,w2,w3` values.  The model configuration is
`Microlensing(parallax=True, orbital_motion="kepler", t_ref=t0)`.

## Source, lens, and planet truth

The source is GULLS catalogue star 1162:

```text
DS = 8.9893 kpc                 R* = 0.487794 R_sun
Teff = 4117.6763 K              log(g) = 4.7527395
theta* = 0.000252352244 mas
F087/F146/F213 mag = 26.2683 / 22.8908 / 21.3381
linear limb u      = 0.511650621 / 0.407200474 / 0.321603086
```

The catalogue row stores the GULLS/genstars `EXTLAW=1` extinctions accumulated
to this source distance:
`A_F087/A_F146/A_F213 = 3.908447788/1.6/0.755638381` mag.  gapmoe instead
expects extinction at its red-clump reference distance.  Undoing genstars'
distance-dependent dust fraction gives
`A_F087,RC/A_F146,RC/A_F213,RC =
3.696616300/1.513282613/0.714684015` mag.  A single near-IR power law is not
valid across F087 because genstars changes branches at 1 micron.

The physical lens system, closed using `kappa=8.1429 mas/Msun`, is:

```text
thetaE = 0.140195691111 mas      piE = 0.144222051019
DL = 7.60672170283 kpc           pi_rel = 0.020219310116 mas
M_total = 0.119377889587 M_sun   M_host = 0.119258630956 M_sun
mu_rel,geo = 1.70688253928 mas/yr
RE = 1.06642960710 AU
```

The companion is `39.7067 M_earth`.  Its physical orbit has
`a=1.49050606165 AU`, `e=0.27477775095`, `P=5.26670109692 yr`, and projected
separation `1.30104412066 AU` at `t0`.  Full orientation and phase values are
in `physical_truth.json`.

Important: GULLS catalogue lens 2230 supplies a blended-field star only.  Do
not use its catalogue mass or distance as the physical lens truth.

## Photometry conventions

- Observatory/band index 0/1/2 means F146/F087/F213.
- Limb-darkening coefficients in that index order are
  `0.407200474, 0.511650621, 0.321603086`.
- In the `.det.lc` numeric table, the columns needed by moasarc are:
  observed normalized flux `[1]`, flux uncertainty `[2]`, noiseless truth
  flux `[3]`, observatory index `[5]`, and full JD `[10]`.
- Pass `time = column[10] - 2450000` to VBM/moasarc in this fixture.
- The ephemeris file itself retains full JD, as required by VBM.
- Profile source and blend flux independently for each band.  Six linear flux
  coefficients are then fitted, so the fixed-truth check uses `dof=N-6`.
- VBM linear limb darkening is set with `VBM.a1`.  The final argument of
  `BinaryMagDark` is numerical tolerance, not the limb-darkening coefficient.

## Validated result

On the saved noise realization:

```text
N = 9145, dof = 9139
VBM:      chi2 = 8975.56494504, chi2/dof = 0.9821167464
lcbinint: chi2 = 8975.01148312, chi2/dof = 0.9820561859
```

The lcbinint evaluation took about 0.38 s for all 9,145 epochs in the recorded
run.  Its maximum relative magnification difference from VBM was `6.95e-4` in
F146, with F146 p99 `5.83e-5`.  The regression suite passed for both engines,
and the LM test moved all 14 parallax plus Kepler parameters before validating
against the full season.

A 32-walker, 5-step emcee smoke run of the same 14-dimensional posterior,
including the gapmoe isochrone/physical prior and all 9,145 epochs, is saved in
`runs/roman_fast_s122_emcee_smoke_corrected_coords_20260720_retry/`.  All 160
stored positions and log probabilities are finite.  With eight posterior
workers it took `13.936 s` for sampling (`2.787 s` per ensemble step) and had
mean acceptance fraction `0.60625`.  Five steps are intentionally insufficient for an
autocorrelation-time or convergence estimate.

Run the focused checks from the moasarc repository root:

```bash
PYTHONPATH=build:../lcbinint/build pytest -q \
  tests/test_roman_fast_binary_gulls_fixture.py \
  tests/test_roman_fast_optimizer_integration.py -vv
```

## Reproduction

Run GULLS from the sibling `../gulls` repository:

```bash
GULLS_BASE_DIR=/rogue1_8/nunota/gulls/ \
  /rogue1_8/nunota/gulls/bin/gullsBozzaOM.x \
  -i /rogue1_8/nunota/moasarc/tests/data/roman_fast_binary_gulls/gulls_roman_fast_binary.prm \
  -s 0 -f 0
```

GULLS supplies the epochs, blending, uncertainties, and fixed random-noise
realization.  Then replace its model signal with canonical VBM truth and
regenerate the plot:

```bash
cd /rogue1_8/nunota/moasarc/tests/data/roman_fast_binary_gulls
python regenerate_vbm_truth.py
MPLBACKEND=Agg python plot_lightcurve.py
```

The random seed is fixed at `20260719`.  After reproduction, rerun the focused
tests and update `truth_validation.json` if product hashes or measured metrics
change.

## Copy-paste context for another Codex

```text
Work with the current Roman fixture at
/rogue1_8/nunota/moasarc/tests/data/roman_fast_binary_gulls/. Read
EVENT_HANDOFF.md and physical_truth.json first. The authoritative dataset is
roman_fast_binary_candidate/roman_fast_binary_candidate_0_0_9007.det.lc;
ignore the older roman_fast_binary_* candidate directories. The event has
s=1.22, q=1e-3, alpha=10.5 deg, u0=0.03, tE=30 d, rho=0.0018,
piEN=0.12, piEE=-0.08, and a full VBM Kepler trajectory. Use
roman_l2_vbm_matched_ephemeris.csv for VBM/lcbinint comparisons. Preserve the
VBM reduced-JD convention and band-specific limb darkening. Before changing
the fixture, run the focused commands documented in EVENT_HANDOFF.md.
```
