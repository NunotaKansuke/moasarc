# M1 local integration results — 2026-09-08

## Final pipeline checkpoint and scope correction

The requested full-seven-physical-parameter pipeline smoke completed:
2x(64 warmup + 64 production), seed 260907, dense mass, depth 6, target
acceptance .9, no retries. It reuses the existing multidimensional benchmark's
nine epochs, observations, fixed c=.4 profile and induced proper joint prior.
Public alpha/q label transformations are inside the adapter/problem mapping.

Production divergences: 0/128; all 10,955 traced U/J evaluations finite;
256 transitions reconciled against saved step counts and divergence flags;
4,368 production leapfrogs finite. Thirteen finite warmup divergences are
retained separately. All 1,152 retained epochs report status 0. All seven
physical parameters varied. HMC+trace wall time was 1062.023 s, excluding
preflight and retained-draw audit. Max R-hat in sampler coordinates is 1.058;
this is pipeline acceptance, not a convergence or global recovery claim.

VBM `ebb6f90` repairs the missing q>1 exchange chain rule in the explicit
Jacobian API. Independent uniform-source FD validates all seven physical
columns; 29 native contract tests pass. MOASARC now has 100 passing tests,
no xfails. The final contact-source dependency was replaced by an explicit
analytic construction under the documented E01 provenance amendment, not by
pretending contact gradients are smooth or LC's equal-axis case is supported.

Fresh matched N=257 forward timing: VBM batch/scalar medians .056025/.059994 s;
LC 2.705410/2.709538 s. Values are bitwise equal, all rows status OK and the
batch uses one native call. These shared-host three-repeat observations do
not establish a general speedup or an all-parameter HMC speed comparison.

The fixed-node independent LD reference was unconverged. Adaptive radial
integration agrees at the initial log density to 7.63e-11, but its broader FD
study was stopped on the user's instruction. The old-engine comparator was
also stopped before completion. Neither partial experiment is a scientific
acceptance or a completed timing comparison. Exact run scripts, successful
smoke, audits and partial logs are archived at
`artifacts/E08/full-parameters-20260908/`.

**Current work is API/connection design, not more numerical testing.** The
user judged the working pipeline and zero production divergences sufficient
for this stage. See [the revised plan](api-integration-plan.md). The older
checkpoints below retain their historical context; they are not instructions
to restart long HMC, refine numerical guarantees, or optimize integrators.

Status: the four LC production failures and both neighboring root-isolation
counterexamples are repaired. Full leapfrog replay (attempt 06) passes with
0/192 production divergences. The installed canonical replay (attempt 07)
also passes with bitwise-identical saved arrays; broader M1 acceptance is not
claimed by this bounded test.

## Latest leapfrog follow-up

Attempt 04 was reproduced with all 13,548 tree leapfrogs recorded and all
seven saved arrays bitwise identical to the original failed run. The trace
reconciles all 384 transitions and every saved production `num_steps` and
divergence flag. All four production failures occur in chain 0 and are native
`critical_value_contains_zero` failures, not finite Hamiltonian energy errors.
One additional warmup proposal has the same failure. The old root library
reproduces the exact failure reason at each physical epoch input.

| Production sample (zero-based) | Global leapfrog | Repaired energy difference |
| --- | --- | --- |
| 16 | 4776 | 0.0034903670 |
| 44 | 5524 | 0.0651602728 |
| 56 | 5908 | 0.0139427985 |
| 95 | 7013 | -0.0044845592 |

These energy differences replay the original position, incoming momentum,
signed step and inverse mass with the repaired potential/gradient. They are
well below the unchanged NUTS divergence threshold 1000. Independent official
VBM posterior values and three-step FD gradients validate all five repaired
proposals; worst scaled J error is 8.76360e-9 versus the unchanged 3e-4 gate.

LC E04 `08d1bf3`, integrated as `810f39e`, adds exact-Dyadic centered polynomial
enclosures and exact point signs only in a bounded retry after failed original
isolation. Successful original root carriers are preserved. No tolerance,
root separation, lift, IFT or topology gate is weakened; no alternate-engine
fallback is introduced. An intermediate always-exact candidate was rejected
after a lift regression and stopped at 2,520 steps. Its 31 captured nonfinite
proposals now all return five status-0 epochs. Both old x/rho neighbor failures
pass the complete three-step FD test, now a normal regression rather than xfail.

Final suites: installed LC 50 passed; MOASARC 96 passed / 4 pre-existing xfails.
C++ preflight has zero failures. All 17 smooth cases and 24 retained independent
estimates pass; true equal-axis degeneracies remain fail-closed. Installed and
isolated builds have bitwise-equal A/J/status/error arrays on 31 curves / 155
epochs. The full installed replay below separately checks whole-run behavior.

Attempt 06 uses the unchanged 2x(96 warmup + 96 production), seed, priors,
tolerances, depth 6, target acceptance .9 and no sampler retries. All 14,186
tree leapfrogs are recorded, with no nonfinite potential or gradient. All
production step energies are finite; production divergence count is zero.
Eight finite warmup divergences are separately retained, not hidden. Maximum
R-hat is 1.014958 and ESS is 54.7101–56.8167; this short smoke is not proof of
posterior convergence or unrestricted seven-parameter recovery. Wall time
881.548 s includes preliminary oracle checks and trace I/O and must not be
compared directly to earlier HMC-only timings.

Installed canonical attempt 07 completed with zero production divergences,
all 960 retained-epoch statuses OK, and all seven saved arrays bitwise identical
to attempt 06 (positions, Fb, Fs, t0, acceptance, divergence flags and step
counts). Its HMC wall time is 805.851767 s, excluding preliminary oracle checks
and the subsequent certificate audit. Retained maximum value/gradient errors
are 4.50539e-8 / 2.14831e-6. The certificate audit is for retained draws, not
every proposal; the all-step trace separately demonstrates finite U/J/energy.
Both requested numerical counterexamples and the bounded HMC gate are now
resolved. No computations remain running. The full installed evidence is
`artifacts/E08/leapfrog-followup/installed-attempt07/lcbinint-validation.json`.

Full evidence and the rejected candidate are retained in
[leapfrog diagnosis](../../../../artifacts/E08/leapfrog-followup/diagnosis.md).
Reproduce with `scripts/e08_trace_leapfrog.py <new-output-directory>`,
`scripts/e08_summarize_leapfrog.py <trace-directory> [--reference <samples.npz>]`,
and `scripts/e08_check_traced_proposals.py <old-trace.jsonl>` in the dedicated
CPU/x64 integration environment. The source/build identities are in the lock
and per-run metadata. No subagents, external agents, pushes or original branch
merges were used.

## Historical checkpoint through attempt 04

The following records preserve the earlier reporting redesign and failed
HMC attempts. Their unresolved-failure statements are superseded above.

All work in this continuation was performed by the primary agent alone.
The adopted playbook, its original source document and the numerical design
now explicitly prohibit subagent/external-agent delegation. Historical reviews
retain their actual attribution. Integration is local to `eco-system/`
branches; nothing was pushed or merged into the original research branches.

## Implemented and verified

- E04: certified critical-event discovery, physical/IFT gates, event-tagged
  integration cells, stable angular reconstruction and one batch value/JVP
  target. Initial result `b378925`; radial follow-up `b46f5b0`, integrated
  as `d8d9607`; reporting/carrier repair `7a7fe7f` is integrated as `6769a6c`.
  New critical-event algorithm is opt-in;
  the legacy algorithm default and structural failure handling are retained.
  The normal-mode budget mask changes as explicitly requested below.
- E05: immutable plan resolution, capability checks, source/native identity,
  common public/native geometry and shape-independent trajectory packing.
  Result `59635d2`, integration `6c0ae21`. Actual native calls remain one per
  full curve at N=1/5/257. No traced cross-engine fallback exists.
- E05 task MOASARC suite: 90 passed, 4 xfailed; latest reporting integration:
  96 passed, 4 xfailed. The xfails
  are two absent synthetic failure-injection hooks and two explicitly absent
  source-labelled corpus cases; real native invalid/zero-budget/strict-mask
  tests are exercised separately.
- E04: all 17 required smooth rows pass full physical/topology and internal
  A/J budgets. Three equal-mass axis degeneracies remain fail-closed. Four
  endpoint fixtures pass all finite-difference perturbations. New/legacy batch
  tests pass 43 checks, with one newly documented pre-existing neighboring
  root-isolation xfail. The prior feature-OFF C++ value/autodiff checks passed;
  no new feature-OFF rebuild is claimed for the reporting follow-up.
- Independent official VBM 5.5 reference: 14 uniform rows have maximum value
  difference `1.55e-12` and all-step Richardson J differences below `5.22e-7`.
  Fixed uniform-disc LD integration and a larger sixth-order low-q stencil
  validate the other three rows: maximum absolute J difference `2.021e-4`,
  below the unchanged `3e-4` budget. Both LD quadrature orders and both step
  scales are retained, not a selected successful step.

## Posterior and short HMC

E08 samples only t0, Fs, Fb in a five-epoch synthetic fixture, with the other
six binary parameters, LD coefficients and quoted errors fixed. Priors are
Normal(0,.01), LogNormal(scale=1,sigma=1), Normal(0,1). These are synthetic
choices, not production recommendations. The compiler's affine/log Jacobians
are checked against an independent normalized NumPy density and VBM disc
oracle at three positions and three finite-difference steps.

Both posterior checks pass. Maximum scaled gradient differences are
`1.55e-6` (VBM) and `3.52e-9` (lcbinint), against `3e-4`.
The bounded NUTS runs use two sequential chains, 96 warmup and 96 retained
draws per chain, target acceptance .9, dense mass and depth cap 6.

VBM: zero divergences, finite draws, maximum R-hat `1.0092`, ESS `55.3–72.3`.
lcbinint attempt 1: 23/192 divergences, not accepted; samples and diagnostics
were retained. A fine t0 scan exposed seven isolated gradient-certification
failures in 2001 points. E04 `b46f5b0` introduces a global sine-square radial
substitution, retaining the same tolerances and refinement cap. The same scan
then has zero failures, all 17 matrix rows and 24 independent reference
estimates pass, and 39 batch tests pass. The unchanged-configuration HMC rerun
finished in 787.01 seconds with 9/192 divergences, finite draws, maximum R-hat
1.0327 and ESS 37.3–50.5. This is still rejected by the unchanged zero-divergence
gate. Both attempts are retained separately; eliminating the coarse scan's
holes did not suffice for HMC acceptance. Actual nonfinite proposal evaluation
points were traced before the next numerical change. The first invalid point
was a broad root-carrier separation failure. Refinement with exact-Dyadic
endpoint signs preserves the 16-width separation criterion and all later
certificates, and fixes this point even in strict mode. The current native
library still passes all 17 smooth matrix cases and 24 independent reference
estimates; no accuracy threshold was relaxed.

## Approximate output and optional reporting

The user explicitly changed the normal-mode contract on 2026-09-08:

```python
plan = moasarc.EvaluationPlan()  # strict=False, warnings disabled
plan = moasarc.EvaluationPlan(warn_on_uncertified=True)  # optional reporting
plan = moasarc.EvaluationPlan(strict=True)  # explicit certificate masking
```

For programmatic diagnostics, use `compile_m1_curve(...).native(True)` and
inspect `status`, `value_error`, `gradient_error` and `aggregates`. Ordinary
`.value()` stays a numerical array; optional warnings are a reporting side
effect, not an extra factor in the likelihood or a different numerical target.

Computed finite A/J estimates survive value/gradient budget exceedance in
normal mode, with unchanged non-OK status and error diagnostics. Strict mode
retains the historical masks. Structural failure and invalid input still do
not fabricate finite values or zero gradients. Warning display works in eager
and JIT/JVP evaluation and does not change the numerical plan hash. Time arrays
are now explicit JVP inputs rather than captured outer tracers; time-shift
derivatives match the negative t0 shift in both engines.

MOASARC code `9b38cd2`, lcbinint `6769a6c`, autodiff-vbm `83ac18e` implement
this reporting contract. The new HMC uses the same data, priors, tolerances,
seed and sampler configuration, but now `strict=False` as requested, plus the
carrier repair. This is not a controlled comparison of masking alone.
Retained-draw certificate counts are audited separately from HMC divergences;
they do not claim certification of all rejected proposals.

Attempt 3: VBM again has zero divergences and identical samples/trajectory
diagnostics to its earlier successful run. lcbinint finishes in 770.20 seconds,
with 3/192 divergences, finite draws, maximum R-hat 1.0172, ESS 25.9–46.4,
mean 23.05 leapfrog steps and mean acceptance .9688. All 960 retained-epoch
evaluations per engine have status OK. lcbinint retained maximum value error
is 4.507e-8 and maximum gradient error is 2.200e-6. Its zero-divergence gate
still fails; this is not silently accepted based on improved R-hat or counts.
Attempt 3 samples and JSON are retained separately before further diagnosis.

The first nonfinite proposal in attempt 3 had a finite density but NaN t0
gradient: a finer radial pass failed an angular-conditioning check and discarded
a complete earlier estimate. E04 `1b18edd` retains complete earlier K/G cell
estimates and finishes the other cells, while keeping GRAD_UNCERTIFIED. Its
integration code is `d97dea7`; test-history merge `3dda84b` changes no native
code. The retained estimate agrees with independent VBM fixed-disc quadrature
at both orders 16/32 and both sixth-order FD step scales, worst absolute J
difference 1.180e-9. MOASARC `bca8d50` pins this runtime for attempt 4.

A separate native self-FD check found two neighboring input geometries that
already fail root isolation in the pre-retention library (x+5e-6 and rho-5e-6).
All three steps remain in a strict xfail; no successful step was selected to
hide the failure. This limits claims about unrestricted parameter-space coverage,
not the independent reference at the retained estimate. Details are preserved
in ecosystem `artifacts/E08/retained-refinement-diagnosis.md`.

Attempt 4, after complete-estimate retention: 4/192 divergences (2.0833%),
774.30 seconds, finite draws, maximum R-hat 1.0585, ESS 25.5–32.0, mean steps
23.03, mean acceptance .9666. All 960 retained-epoch evaluations have status
OK; maximum value error 4.506e-8 and maximum gradient error 2.149e-6. This
still fails the unchanged zero-divergence smoke gate. The known invalid
proposal from attempt 3 is fixed, but the four latest divergences have not
been causally attributed. Retained-state certificates do not certify every
proposal, and changed numerical trajectories need not improve divergence
counts monotonically. Next work is proposal-level diagnosis of the remaining
failures, keeping the two known neighboring root-isolation counterexamples
separate from unproven explanations of the sampler behavior.

This is an integration smoke, not proof of full seven-parameter recovery,
multimodal exploration, production convergence or scientific acceptance.
E06's independent Galactic-prior/provider validation remains separate from
this deliberately small synthetic posterior.

## Timing

Final `3dda84b` / `83ac18e` matched warm CPU measurements (median of three
synchronized repetitions; same strict plan within each engine/profile):

| Engine/profile, 257 epochs | Batch seconds | Scalar seconds | Scalar / batch |
| --- | ---: | ---: | ---: |
| VBM, uniform | 0.05701 | 0.06027 | 1.057 |
| lcbinint, linear LD c=.4 | 2.72594 | 2.72905 | 1.001 |

At N=1/5/257, every native row has status OK, batch/scalar values are exactly
equal, and the full curve contains one native forward invocation. These
measurements do not demonstrate a large speedup. Compare batch and scalar only
within the same engine/profile, inputs, tolerances and plan. Compilation is
excluded and outputs are synchronized. Do not compare the VBM uniform and
lcbinint LD timings as though they were the same numerical task. Unavailable
total work counters are `-1`, not zero or partial counts labeled as totals.
The host is shared rather than exclusively reserved; the three repetitions
are descriptive measurements, not a statistically established speed claim.

## Reproduction and retained limits

Use `/rogue1_8/nunota/moasarc-ecosystem/envs/integration/bin/python` with
`JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1` and BLAS threads set to
one. Run `scripts/e08_m1_validation.py --output-dir <artifact-directory>` and
`scripts/e08_batch_timing.py` from the integration MOASARC checkout. Samples,
reference checks, metadata and hashes are retained in ecosystem artifacts/E08.
The final `ecosystem-lock.json` records the tested combination and explicit
LC HMC rejection, not just a requested dependency version or a claim of M1
acceptance. Computation and timing are finished; no follow-on run is active.

Known unrelated/pre-existing limits remain visible: two legacy lcbinint
scalar-epoch tests fail identically with the prior absolute-error correction
binary; GAPMOE's last full baseline was 182 passed and five pre-existing
failures (four baseline-identical, one x64-sensitive exact-zero assertion).
E06 focused checks passed. Neither set is silently relabeled a full-suite pass.
E07 is unadopted and nonblocking. M2/M3 and production-prior choices were not
started. Original dirty research worktrees were preserved; only the user's
requested workflow amendments were made in the original autodiff-vbm docs.
