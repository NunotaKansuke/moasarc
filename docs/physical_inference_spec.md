# Physical-inference production specification

This is the one production path for a finite-source Roman binary-lens event.
It deliberately avoids separate, partially overlapping nuisance and source
prior modes.

## Scientific target

The target is the static binary-lens, annual-parallax posterior in the nine
light-curve coordinates

`t0, u0, tE, alpha, rho, s, q, piEN, piEE`.

Keplerian orbital parameters are intentionally excluded from the first
physical run.  They are a subsequent model comparison, not fixed nuisance
parameters in this target.

## Nuisance treatment

Use Gaussian likelihood with `flux="marginalize"`, once per photometric
dataset.  This is the only production flux mode.

For a design matrix with source and blend columns, the implementation
analytically marginalizes `(Fs, Fb)` and the per-dataset multiplicative error
scale `k` under the scale-invariant prior `p(k) ∝ 1/k`.  Consequently, `k` is
not an independently sampled or separately selected mode.  `LightCurveData.k`
is a fixed reporting/calibration convention; `emin` remains a fixed,
externally justified error floor.

`flux="fit"` is for optimization and diagnostics only.  `flux="sample"` is
for explicit calibration/blending studies only, and is not a third production
analysis path.

## Source and physical marginalization

The source factor is one joint integral, evaluated on the same deterministic
Sobol node for each walker:

1. draw conditional `Fs` values from the analytic flux-marginal posterior;
2. convert multi-band source fluxes to calibrated apparent magnitudes;
3. evaluate the Roman isochrone/CMD likelihood and obtain the corresponding
   theta-star distribution;
4. pass both the theta-star node and those magnitudes to the gapmoe Galactic
   density; gapmoe marginalizes the remaining physical variables, including
   source distance for the static parallax parameterization.

This replaces the two public low-level arrangements `theta_star(...)` plus a
separate fixed-magnitude `galactic_prior(...)` in the production API.  A
single high-level `source_physical_prior(...)` entry point should own the
calibration, isochrone, theta-star scatter, `vEarth`, and gapmoe provider.
The low-level hooks remain supported for experiments.

## Samplers

There are two algorithms, but only one target definition:

* `EnsembleSampler`: short validation and posterior-chain diagnostics.  It
  does not estimate evidence.
* LAPS distillation plus pocoMC bridge: production sampler and evidence
  calculation.  Distillation builds only the reference density `q0`; pocoMC
  samples the same exact target through `log target - log q0`.

No sampler gets a sampler-specific likelihood or prior mode.

## Run sequence

1. deterministic posterior smoke test at the injected Roman event;
2. short native ensemble and short LAPS+pocoMC runs; compare shared
   posterior summaries and finite-node fractions;
3. freeze all calibration, Sobol seeds/node count, gapmoe histogram checksum,
   bounds, and software revisions in a run manifest;
4. launch the long LAPS+pocoMC production run; use the ensemble only as a
   convergence cross-check.
