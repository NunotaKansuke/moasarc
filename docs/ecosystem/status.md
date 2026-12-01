# Ecosystem execution status

## Current: nonsingular Kepler/Galactic target route — 2026-09-28

The MB21333 nonsingular construction is now the standard HMC route for the
Kepler Galactic adapter.  The target uses `(e_p,e_q,lam)` rather than the
classical `(e,omega,nu)` diagnostics, so the Galactic map and its autodiff
Jacobian do not normalize the LRL vector by `e`.  The Kepler photometric
kernel likewise propagates a Cartesian reference state with the implicit
elliptic delta-E equation instead of constructing an LRL unit direction.

Focused gate: **44 passed** across the Kepler adapter, Galactic adapter,
reference-rebase, and geometry tests.  Exact `e=0` and near-circular probes
have finite values and gradients.  Real-data legacy-pilot probes using the
event tool and GAPMOE integration checkout were finite for both events:

| event | rows | target dimension | log density | gradient norm | e |
| --- | ---: | ---: | ---: | ---: | ---: |
| OB171630 | 19,339 | 47 | -144981.9168 | 2.7527e4 | 8.326e-5 |
| KB230598 | 77,843 | 87 | -510533.3514 | 4.8993e5 | 6.240e-4 |

These are target-connectivity checks at legacy pilot points, not fitted
posterior results.  The existing inference-API worktree changes remain
unrelated and are preserved.

## Previous: unified circular/Kepler orbit-adapter target route — 2026-09-25

`CircularOrbitPhysicalAdapter` and the new independent
`KeplerOrbitPhysicalAdapter` now implement a common raw-context decode
contract. `ParameterizationConfig(orbit="circular"/"kepler",
orbit_adapter=...)` routes raw priors, adapter-derived physical orbit values,
and the adapter-owned orbit Jacobian through `CompiledTarget`; `model.nuts()`
uses that same route without a caller-written target closure. Circular output
is `(g1,g2,g3)`. Kepler uses `(DS_raw,q1,q2,a1,a2)` and outputs
`(g1,g2,g3,lom_szs,lom_ar)`.

The Kepler chart supports explicit thermal, uniform-e (`sqrt(e)` natural
coordinates), and bounded rayleigh/direct eccentricity modes. The e=0 map is
continuous with the q circular algebra and `lom_ar=1`; MOASARC's existing
Kepler geometry now has a deterministic circular-pivot basis and finite
reverse gradients. Epoch mismatch with `MicrolensModel.t_ref` is rejected.

Focused gate: **37 passed** (`test_kepler_orbit_adapter.py`, circular adapter,
velocity chart, and HMC core). The broader API/geometry run is **66 passed, 2
failed** on the pre-existing roundoff-level VBM exact-array assertions; no new
orbit failure was observed. Full-suite acceptance and real-data HMC remain
out of scope for this slice. See
[the unified pipeline contract](orbit-adapter-pipeline.md).

## Current: MB21333 velocity-stereographic orbit chart — 2026-09-25

The reusable `velocity_stereographic` chart is now present in MOASARC. It
samples `(DS_raw, z_v1, z_v2)`, maps to the old manual ratio block, and adds
the JAX autodiff `log|det d(old)/d(new)|` term exactly once. The new
`CircularOrbitPhysicalAdapter` now connects that block to physical
`(g1,g2,g3)` and the ordered GAPMOE circular interface without importing a
likelihood or duplicating GAPMOE's physical Jacobian. DS raw affine context,
MB21333 constants, theta-star scatter ownership, coordinate orders and runtime
provenance are explicit metadata. The chart is an independent family:
`linear` remains available, `q` remains reserved, and Kepler/eccentricity
vectors are not included. Focused coverage is in
`tests/test_velocity_stereographic.py` and
`tests/test_circular_orbit_adapter.py`; the latter includes an independent
old-algebra golden comparison and optional GAPMOE physical-output check.
The focused chart/adapter gate is **17 passed**. The full canonical MOASARC
suite is **169 passed, 7 failed**; all seven failures remain the pre-existing
autodiff-vbm native exactness/provenance checks (roundoff-level equality and a
native hash), not orbit/adapter regressions.

## Current: API and branch organization — 2026-09-09

The higher-order geometry and engine connection is now at a deliberate
checkpoint. The public standard flow is `MicrolensModel` -> `BayesModel` ->
`predict`/`compile`/`nuts`; `EvaluationPlan`, `compile_m1_curve` and
`NativeM1Batch` remain advanced fixed-plan interfaces. The four integration
repositories use `eco-system/integration` as their canonical local branch.

Clean, fully merged task worktrees and duplicate local aliases were removed.
The unmerged LCBININT E04 branch, dirty original checkouts, named archives,
remote branches and existing research worktrees were preserved. Direct finite
source prepared FFI expansion, VBM cross-call warmup and broader scientific
acceptance remain optional follow-up work, not API-connection blockers. See
[the repository/API map](repository-organization.md).

## Latest: owned geometry and engine workspace connection — 2026-09-08

The high-order batch connection is implemented. MOASARC owns trajectories,
annual/ground/space observer projections, circular/Kepler lens orbits, four
xallarap modes and the physical chain rule. Engines receive only geometry and
fixed integration controls. Observer work is prepared once, repeated geometry
is JIT compiled, and value/JVP requires one native Jacobian call per dataset.
No extra user-facing cache or geometry API is required.

LCBININT runtime `b3661c3` retains a worker-local magnifier and up to 1,024 exact
geometry/Jacobian results per worker. The current critical-event route bypasses
its older caustic cache; exact-result hits are not approximate warm starts or a
claim of faster changing-parameter HMC. Reset, changed keys and concurrent
workers are tested. VBM needs no ABI change; its existing geometry FFI is used.

Final MOASARC suite: **152 passed** in 60.92 s. LCBININT native batch suite:
**18 passed** in 3.25 s. The runnable two-band example passes, and a wheel build
verifies the bundled ephemeris hash. Tests include native geometry agreement,
all active parameter gradients through both engines at two FD steps, high-e
Kepler residuals, zero-rate/zero-amplitude derivatives and prepared-data guards.
Historical build fixtures are preserved; the new native fingerprint is an
additional runtime record, not an overwritten E04 result.

See [the geometry contract](geometry-bridge.md) and
`artifacts/geometry-bridge-20260908/` for reproducible timing and provenance.
Binary-lens/single-source batch physics is connected; other multiplicities,
GP/Student-t and critical-event continuation/multiband-moment reuse remain
separate extensions. Prepared parallax differentiates physical parameters,
not observation times or ephemerides. No new HMC or global numerical-acceptance
campaign was run. All work is local and single-agent; originals are preserved.

## Previous: explicit microlensing boundary and higher-order configuration — 2026-09-08

MOASARC commit `48dde4d` now requires every `BayesModel` to receive an
explicit `microlensing=MicrolensModel(...)`; the constructor no longer creates
an implicit static model. The runnable API example declares static and
higher-order (`parallax`, `terrestrial`, circular orbital motion and xallarap)
configurations. The latter is validated and preserved, then rejected by the
current static-only adapter with an explicit `NotImplementedError`; there is no
silent static fallback. The integration environment rerun is **124 passed** in
29.58 s, and `examples/api_pipeline.py` produced finite values/gradients with
status 0 for both static two-band datasets. This confirms the public boundary,
not numerical acceptance of higher-order effects.

## Previous: public API pipeline implemented — 2026-09-08

Runtime commit `12db902`: full suite **122 passed, 0 failed/xfail** in 29.18 s.
The two-band example also ran successfully with both native status arrays 0
and finite posterior value/gradient. Evidence is
`artifacts/API-pipeline-20260908/manifest.json`. All work remains local;
no subagents, native rebuild, external push or original-branch merge was used.

Ordinary finite/point models now use the explicit whole-curve batch route.
Numerics resolves per dataset, with automatic LD packing, a documented legacy
compatibility path and conflict rejection. Prepared adapters/JIT targets are
reused between prediction and likelihood; identical batch configurations also
share within a model. Stateful legacy instances are not shared. Configuration
queries perform no magnification solve; opt-in prediction diagnostics reuse
one forward call. Ordinary JVP uses one native Jacobian call, not a second
forward call. Configuration drift after preparation is rejected.

The README and runnable `examples/api_pipeline.py` describe the current public
flow and explicit photometric priors. The example compiles a two-band posterior
without sampling. Detailed implementation scope and remaining feature extensions
are in [the API plan](api-integration-plan.md). No new long HMC, precision scan,
native numerical algorithm or integrator-performance campaign was introduced.
The historical smoke remains evidence for its original target, not a timing
or convergence claim for every public configuration.

## Current priority — API integration, 2026-09-08 user correction

The pipeline smoke is complete; do not continue numerical tuning as the next
task. Full seven-parameter M1 HMC completed with 0/128 production divergences,
10,955 finite U/J tree steps and all 1,152 retained epoch statuses OK. The
current MOASARC suite has 100 passes, no xfails; VBM contract tests have 29
passes. The q>1 explicit-Jacobian chain-rule fix is VBM `ebb6f90`.

The user explicitly redirected work toward surrounding APIs and connections.
The unfinished legacy comparator, adaptive reference study and comparator
watchdog were stopped; completed and partial artifacts are preserved under
`artifacts/E08/full-parameters-20260908/`. No extra warmup or convergence
campaign is required before API work. Contact/axis limitations and incomplete
scientific validation remain documented, not hidden or promoted to blockers.

Next: follow [API integration plan](api-integration-plan.md), starting with the
existing public API and one standard user flow; then configuration/adapter
ownership, result/diagnostic handling, and minimal examples/connection tests.
Do not resume the historical numerical next-actions below automatically.
Primary agent only; preserve dirty originals and make no external push/merge.

## Active execution rule — 2026-09-07

All remaining work is owned by the primary agent alone, as explicitly required
by the user. Do not start subagents or external coding/review agents. Owner and
reviewer labels in historical records below describe past work, not future
assignments. Remaining checks are self-review and independent numerical
validation. Continue toward M1 acceptance without changing scientific gates.

## Current leapfrog follow-up — 2026-09-08

The four attempt-04 production divergences are now causally traced: a replay
of all 13,548 tree leapfrogs reproduces all saved arrays bitwise. Each failing
step hits `critical_value_contains_zero` in one native epoch. Exact evaluation
of the same frozen polynomial, retried only after failed original isolation,
repairs those four inputs, the warmup failure, and both prior neighbor cases.
All five proposal gradients match independent VBM posterior finite differences
to 8.764e-9 scaled error. The four repaired local energy errors are below .066.

E04 `08d1bf3`, integration LC `810f39e`: 50 installed batch tests pass; MOASARC
`8893d63`: 96 pass / 4 pre-existing xfails. C++ preflight has no failures;
all 17 smooth matrix cases and 24 independent estimates pass. The intermediate
always-exact candidate was rejected after exposing a lift regression; the
final bounded retry preserves all successful original carriers. Its 31
captured failing proposals now have 155 status-0 epochs.

Attempt 06 (isolated, full leapfrog trace) completed with 0/192 production
divergences and all 14,186 traced U/J evaluations finite. Attempt 07 (installed
canonical HMC validation) also completed with zero divergences and all seven
saved arrays bitwise identical to the traced run, at unchanged tolerances,
priors, seeds and sampler settings. All 960 retained-epoch statuses are OK.
The requested repairs and bounded HMC smoke are complete. No jobs remain
running; broader scientific acceptance is not inferred from this short run. See
[the full diagnosis](../../../../artifacts/E08/leapfrog-followup/diagnosis.md).
The lock records the completed installed evidence and retains earlier failures.

## Earlier reporting checkpoint — 2026-09-08

The user-requested best-effort result/reporting
contract is implemented in MOASARC `9b38cd2`, lcbinint `6769a6c` (E04 result
`7a7fe7f`) and autodiff-vbm `83ac18e`. Normal mode retains computed approximate
A/J with non-OK status and error estimates; warnings are opt-in. Strict masking
remains explicit. Actual structural failures are not hidden.

The two prior lcbinint HMC attempts (23 then 9 divergences) remain rejected.
The first nonfinite proposal in attempt 2 exposed a coarse root-carrier
separation failure. Exact-sign carrier refinement fixes that point without
relaxing separation/IFT/topology gates. All 17 smooth matrix cases, 24 independent
reference estimates, 42 installed batch tests, and MOASARC 96 tests pass;
4 existing MOASARC xfails remain. Equal-axis degeneracies remain fail-closed.
New VBM HMC: zero divergences, all 960 retained-epoch statuses OK, samples
identical to the earlier successful run. New lcbinint HMC has 3/192 divergences
and is still rejected, with all 960 retained-epoch statuses OK. The run used
the same tolerances, data, priors and sampler configuration, now strict=False.
The first nonfinite proposal was traced to a failed finer angular pass that
discarded a complete earlier estimate. E04 `1b18edd`, integrated as `d97dea7`
and test-history `3dda84b`, now retains that estimate as uncertified; independent
reference worst J difference is 1.180e-9. Attempt 4 completed at MOASARC
`bca8d50` with 4/192 divergences and is rejected (finite draws, all 960 retained
epoch statuses OK, max R-hat 1.0585, ESS 25.5–32.0). The requested reporting
change and retest are complete; M1 HMC acceptance remains open. The latest
divergences still need proposal-level causal diagnosis, not a relaxed gate.
Latest suites: MOASARC 96 passed/4 xfailed; LC 43 passed/1 xfailed.
The new LC xfail preserves two pre-existing neighboring root-isolation failures,
not a selected successful finite-difference step.
The final lock records the tested runtime and its explicitly rejected LC HMC
outcome, not a claim of M1 acceptance. Earlier timing is historical; the final
matched timing is recorded in the M1 results report.

The sections and owner labels below are retained chronological history;
the current state above supersedes earlier pending/blocked checkpoints.

## Current E04 continuation checkpoint — 2026-09-07

The generic numerical task is verified-local only at lcbinint `587aaef4ceb163e29e4a022cc55de3dc15547a99`:
duplicate identity (`f668df7`) and exact-center seed polishing (`587aaef`) both
have independent limited review PASS. The unchanged matrix now passes **16/17
required smooth geometry rows** (16/20 overall), up from 7/17. Focused tests
assert recovered q-exchange/LD geometries and whole radius-square containment;
the same tests fail on the pre-seed version. This does not validate LD weights.

The final low-q row remains unresolved. A separate exact-root-Newton draft
regressed the matrix to 0/20 and was rejected, preserved as an artifact, and
removed from the task checkout using targeted patch reversal. The approved
core hash `5cdc0b1e8460470855dbfee3b38656ff6596b54f2e80685075bcdf93a0810237`
and clean `587aaef` checkout are restored. Parent rerun confirms focused zero
failures and 16/20 matrix successes. Next: identify the exact rejected lift
stage in the preserved low-q draft before designing a root/lift coupling fix.
See [current ticket](tasks/E04-generic-tangency.md) and
[disposition](../../../../artifacts/E04/generic-tangency/low-q-exact-center-disposition.md).

Installed integration binaries and `ecosystem-lock.json` remain unchanged.
Physical/IFT/topology/band gates, E05 integration and E08/M1 remain incomplete.
The table below records earlier milestones; its integrated E04 row refers to
the original batch implementation, not this unfinished generic finder.

| ID | State | Owner / model | Worktree | Base SHA | Result SHA | Dependencies | Verification | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | integrated | Terra / medium | `/rogue1_8/nunota/moasarc-ecosystem/tasks/E00/moasarc` | `2a886d6b992a80017f36d8bbb7e87718eca5fbb1` | `51c0aecda112a0df232d9870e5f1342cc674e112` | none | [baseline log](../../../../../artifacts/e00-baseline.log), [import log](../../../../../artifacts/e00-import-provenance.log) | Begin E01 only after reviewing this lock and the adopted playbook. |
| E01 | integrated | Sol / high then Terra / medium | completed MOASARC E01 worktree | `72d5b34e248ce5d13ecf26a1f157d483a23af31d` | `d0eb3b54906e708d50e60995673530265f198959` | E00 | [E01 evidence](../../../../../artifacts/E01/) — integration full `47 passed, 34 xfailed` in 14.87 s; E02 runtime and fresh contract-base focused runs each `20 passed, 34 xfailed` | Start E03 and E04 from their pinned integration dependencies. |
| E02 | integrated | Terra / medium | completed lcbinint E02 worktree | `519dbd3` | `bfa8b5e` | E00 | [E02 logs](../../../../../artifacts/E02/) — C++ 2/2, Python epoch 20/20, 48-condition value/state differences 0, deep certification 12 conditions at 1.13755x, integration rebuild + MOASARC 27/27 | Await E01; E04 may then use this integrated lcbinint result. |
| E03 | integrated | Terra / high, Sol review | `integration/autodiff-vbm` | `9646fa379c3ff80c6636bd30ea666bc8b69f4430` | `6d14c6d`, merged `75f6f11` | E01 | Review PASS; explicit fork `49d8ac9`; explicit deep policy v2 passes the previously uncertified regular epoch; default v1 preserved | E05 consumes the resolved policy and runtime identity. E07 value-only remains unadopted and M1-nonblocking. |
| E04 | integrated | Terra / high | completed lcbinint E04 worktree | `25fcfb5e7bf3f79c41bf3c9ff6015c5d44f31b73` | `a43120c` | E01, E02 | [E04 logs](../../../../../artifacts/E04/) — review passed; focused 37 and JAX-IR 43 checks passed; fixed-LD ordinary/JVP closure; x64 integration full `50 passed, 32 xfailed` in 15.41 s; batch `0.822 s` vs same forced-finite scalar `1.467 s` | Await E03; then E05 joins the two engine adapters. |
| E06 | integrated | Terra / high, Sol review | completed MOASARC and GAPMOE E06 worktrees | MOASARC `a219898`; GAPMOE `2bc90df` | MOASARC `543ac3d`; GAPMOE `293c5c0` | E01 | [E06 metrics](../../../../../artifacts/E06/gapmoe-e06-murel-metrics.json) — independent raw-table NumPy oracle; review passed; integration focused MOASARC `9 passed`, GAPMOE `23 passed`; MOASARC full `59 passed, 32 xfailed`; GAPMOE full `182 passed, 5 failed`, with four baseline-identical failures and one x64-sensitive pre-existing exact-zero assertion | Await E03-dependent model assembly and posterior validation. |
| E05 | in progress | Terra implementation/review | `tasks/E05/moasarc` | `de11451` | `6c0d639` (code review PASS, not integrated) | E03, E04 | Independent review: explicit-plan VBM ordinary/JIT/JVP/aux bit closure, traced theta/times inputs and native call counts pass for N=1/5/257; 7 focused tests pass. lcbinint numerical acceptance remains open | Complete E04 error-unit correction; resolve the additional radial-tangency algorithm work before combined acceptance. |
| E08 | pending dependencies | per playbook | not created | pending E05 | — | E05, E06 | — | Run synthetic posterior/reference-gradient/short-HMC validation after E05 numerical acceptance. |
| E07 | deferred (nonblocking) | per playbook | not created | E03 | — | none for M1 | Same-target value-only alternative is not adopted; historical different-target speedups are not comparable | Retain as a future candidate; do not block M1. |

## E00 evidence

The first MOASARC baseline in the dedicated environment was `20 passed, 7
failed`: all failures were the explicit autodiff-vbm error that its native FFI
had not yet been built.  The documented native build entry point was then run
in the isolated autodiff-vbm checkout.  Repeating the same baseline produced
`27 passed`; the four package imports and the autodiff-vbm native import also
succeeded.  This is environment bootstrap evidence, not numerical acceptance.

The `lcbinint` editable build initially failed before `GSL_ROOT` was set.
It succeeded with `GSL_ROOT` and `CMAKE_PREFIX_PATH` set to
`/rogue1_8/nunota/local/gsl`; the installed extension links to that GSL.

The original checkouts remain untouched.  Their observed dirty states and the
verified clean integration worktrees are retained in `ecosystem-lock.json`.

E06's smooth murel acceptance used an independent NumPy oracle constructed
from the raw grouped histogram table.  Its worst distance-prior-weighted TV
mean/p95 were `0.006609`/`0.015113`, and its worst `(ML,DL,DS)` marginal
change was `2.0182e-05`, below the respective `0.05`/`0.15` and `5e-3`
limits.  All normalization, positivity, node-parity, zero-group, JVP,
reverse-gradient, and boundary checks passed.  The integration GAPMOE suite's
fifth failure appears only with global JAX x64 enabled and is the existing
`consistency_tol=0` precision-sensitive assertion; E06 focused tests remain
clean and the other four failures exactly match the pinned baseline.

## Resumed numerical follow-up (2026-09-07)

E04's prior ABI integration does not imply that the newly exposed E05
five-epoch numerical fixture is accepted. Correctly isolated cap trials from
64 through 1024 panels do not converge its final-epoch Jacobian. See
[the updated diagnosis](../../../../../artifacts/E04/regular-uniform-last-epoch-diagnosis.md).
The cap is not being increased in the accepted runtime. The gradient-error
unit correction is being implemented separately, and internal radial
tangency handling is under read-only mathematical diagnosis. No tolerance
relaxation, failed-epoch exclusion, or cross-engine traced fallback is
authorized by this result. E08 remains pending.

Read-only mathematical review found that global any-image support discovery
and union merging do not retain internal component tangencies. This is a
plausible mechanism, not yet an epoch-specific causal proof; see
[internal-tangency diagnosis](../../../../../artifacts/E04/internal-tangency-diagnosis.md).
A component-aware critical-event prototype is additional algorithm work and
has not been started. The isolated absolute-gradient-unit fix `dc7d1fe`
plus non-finite-estimator guard `b639b11` pass the C++ focused test and 18
native batch tests. The isolated native SHA-256 is
`f46a60d3a5d412657106c91af91ad11d46256f04cec14e137e9c725664435346`;
[reproduction details](../../../../../artifacts/E04/absolute-gradient-units-dc7d1fe.md)
include the rho-normalization term and non-finite regression. Sol's final
limited review of `b639b11` is PASS: the absolute-unit and non-finite guard
fixes are verified-local, not integrated. E04 numerical acceptance and M1
remain incomplete. The installed integration runtime and validated lock
remain unchanged. The user subsequently authorized the bounded
component-aware internal-tangency prototype. That bounded experiment is now
verified-local with Sol review PASS: the global band search jumped across an
actual empty gap; shared split support restores strict native status 0 at
unchanged tolerances. Independent VBM value/FD differences are `1.88e-11`
and at most `1.38e-8`, respectively. Four nearby points also pass strict
diagnostics, and the other four regular epochs retain bitwise A/J equality.
See [the bounded task ticket](tasks/E04-tangency-prototype.md) and
[the result and reproduction artifacts](../../../../artifacts/E04/tangency-prototype/results.md).

This is a fixture-local prototype, not an integrated production repair.
Generic event coverage and degeneracy handling remain open; E05/M1 and E08
remain incomplete. The E04 task checkout stays clean `b639b11`, integration
stays `892ac5b`, and the validated runtime lock is unchanged. No speedup is
claimed from the incomplete prototype work counters or single-call timing.
Unrelated M2/M3 research remains outside scope.

## Generic continuation authorized

The user has now authorized generic discovery, broader validation, and
continuation toward the existing M1 integration milestone. Numerical design
and a bounded fixture matrix are in progress; see
[the generic E04 ticket](tasks/E04-generic-tangency.md). Development remains
isolated from the installed integration runtime until reviewed acceptance.

The diagnostic now rediscovers all six events with canonical LD and MP100
coefficients. Outward-f64 coefficient construction passes structural-zero and
MP-containment cross-checks; complete positive-root isolation is still being
validated. Newton stopping and outward auxiliary arithmetic are being corrected
before judging the precision floor. A bounded exact-dyadic coefficient fallback
is conditionally authorized if that floor remains limiting. This is not yet
generic-finder acceptance; installed binaries and the validated lock are unchanged.

The conditional exact-dyadic diagnostic has now isolated all six positive roots
on the original fixture. Exact center-point evaluation also brings all six
physical chart-lift boxes inside the unchanged endpoint-width budget. Final
event-identity/topology gates and review remain open, followed by production
connection and the bounded matrix. This is still isolated feasibility work;
E04/E05 integration and E08 are not yet accepted.

The rounded-sx/invalid-dyadic diagnostic is now reviewed PASS (16 units, six
roots/lifts, all 15 MP coefficient checks). Generic core implementation has
started in the dedicated E04 worktree, with a 21-case preflight before any
primal/Jet/FFI connection. The new path remains opt-in and must preserve the
E01 positive-parameter domain and legacy defaults. See the generic E04 ticket
for the accepted coverage argument and remaining physical/IFT gates.

A simplified port that did not preserve exact/interval certification was
rejected before commit or installation. Generic preflight is therefore still
pending, not a demonstrated failure of the accepted method. The current
bounded implementation step is a faithful numerical-kernel port by Sol/high;
the prior core writers are stopped and full-plan acceptance remains fail-closed.

Faithful numerical port `2f6acd0` now reproduces six certified events through
the generic numerical API; arithmetic/invalid tests pass. Independent review
and numerical-only matrix execution are underway. Full finder success remains
deliberately false until the remaining physical, IFT and support gates close.

The corrected matrix harness is committed at E04 `0de51f7`: 7/17 required
smooth cases pass numerical enumeration/lifting (7/20 geometry rows overall),
and the separate collapsed-radius probe is rejected. The earlier 9/20 run
used the wrong native q for signed-u0 rows and is retained as invalid evidence.
Six rows reject ambiguous lifts; bounded instrumentation shows identical tan
boxes and reciprocal tan/cot representations among these failures. No merge
fix or tolerance change has been made. Other lift/isolation failures remain.
See [matrix results](../../../../artifacts/E04/generic-tangency/numerical-matrix-results.md).
Independent review is now running after two model-capacity failures; it has
not yet approved the kernel. The task core is restored and clean, and installed
integration binaries and the validated lock remain unchanged.

The independent numerical review required two certificate fixes. These are
now saved as E04 `d8e0a3e` and independently re-reviewed PASS for those findings:
outward Krawczyk displacements and full positive radius-square containment in
the isolated U box, with boundary regressions. Focused six-event reproduction
passes; the unchanged numerical matrix remains 7/17 required smooth passes
(7/20 overall). This is not generic-finder acceptance. Next is certified
duplicate-event identity, then remaining lift/isolation failures and physical
support construction; see the current E04 ticket. Nothing was installed or
published, and M1/E05 integration/E08 remain incomplete.
