# E04 generic critical-event discovery and M1 continuation

User authorization: continue from the reviewed local prototype through generic
implementation, broader numerical validation, integration, and the existing
M1 acceptance workflow. No push, publication, original-branch merge, unrelated
M2/M3 work, or change of scientific tolerances is authorized.

## Verified starting point

- Host: `rogue1`.
- E04 worktree: `tasks/E04/lcbinint`, clean
  `b639b11fd553862f08636d1d8d7bccae38cf2367`.
- Installed integration lcbinint remains `892ac5b`; do not overwrite its
  extension with development builds.
- The prior [local prototype](E04-tangency-prototype.md) demonstrated a real
  empty gap inside a falsely connected radial band. Supplying corrected
  support to both primal and Jet restored strict native acceptance locally.
- It is not a reusable HMC algorithm: seeded fixture coordinates and
  neighborhood dispatch must not enter the generic implementation.

## Work allocation and immediate gate

Sol/high owns the numerical design and independent review. Terra/high owns
implementation and bounded tests in the dedicated E04 worktree or isolated
development build. The parent owns status, cross-repository adoption, and
runtime locks. No overlapping source writers or extra sub-agents.

Before coding the generic finder, select a finite candidate-enumeration or
otherwise checkable topology-preserving method. Specify scaling, root-count
or coverage checks, physical-event validation, duplicate/coincident event
handling, and fail-closed degeneracies. A dense grid or multistart Newton
alone is not a completeness certificate.

## Implementation contract

1. No fixture-specific coordinates, event seeds, or neighborhood switches.
2. Retain event radius, angle/branch identity and the information required for
   endpoint IFT. Preserve disconnected bands and internal topology changes.
3. Construct one final support shared by adaptive primal and Jet; no
   forward/JVP target drift or per-epoch Python callbacks.
4. Preserve absolute normalized K/G errors and non-finite failure guards.
   Uncertain coverage or unresolved degeneracy is not an `OK` row.
5. Use a distinct static refinement policy for the new numerical target;
   preserve the old default until explicit adoption. Record actual policy,
   source commit, and native hash in the MOASARC plan at integration.
6. Preserve CPU/f64, fixed LD configuration, strict/non-strict semantics, and
   native epoch batching. Keep ABI buffer layout unless a version bump is
   explicitly needed and reviewed.

## Bounded evidence, then integration

Begin with 15–25 deterministic epochs from existing E01 fixtures: the five
regular epochs, signs and q exchange, equal-mass/axis cases, fixed LD, smooth
near-caustic cases, and explicit degeneracy/refusal probes. Separate required
smooth success from safe rejection. Do not add favorable cases as substitutes
for any failing required fixture.

Use the unchanged E01 value and absolute-gradient budgets. Validate successful
rows against independent tight VBM values where physically matched, and
multi-step finite differences of a tight same-engine reference. Verify
ordinary/JIT/JVP/aux identity and actual native call counts before adoption.
Track work honestly: discovery, event refinement, and Jet work must either be
counted or explicitly marked unavailable. Timing includes discovery/refinement
and separates compilation from synchronized warm execution.

Build `-j2`, `OMP_NUM_THREADS=1`, CPU/f64. After two cause-based attempts at
the same failure without progress, return a minimal reproducer for design
review instead of widening scans, caps, or tolerances blindly.

Artifacts: `artifacts/E04/generic-tangency/` under the ecosystem work root.
Save source identities, exact commands, runtime hashes, generated case data,
metrics, failures and review findings. Review and combine the updated E04
with E05 before E08 synthetic posterior/gradient/short-HMC validation. A
completed run or local finder success is not itself M1 acceptance.

## Enumeration design checkpoint

The selected candidate construction uses the discriminant of the
`tan(theta/2)` quartic. Symbolic checks give `Disc = R^4 H(R^2)` with
`degree(H)<=14`. Every candidate must be lifted back to the original angular
equations, including the complementary chart, before becoming a physical
event. Coefficient/root-count checks alone on a rounded polynomial are not
a completeness proof for the original lens equations.

The first isolated enumeration probe used long-double coefficient assembly
and double GSL roots. It incorrectly retained a theoretical zero at `R^34`
as a degree-15 H coefficient (`6.73e-16`, coefficient scale `3.16e4`). Its
Sturm implementation also skipped uncertain small signs and did not enforce
degree descent, so its reported root count is not acceptance evidence.
Source review found no mismatch in the quartic/discriminant formulas: this
is a counterexample to naive floating assembly and exact-zero trimming.

The next bounded check uses a higher-precision coefficient oracle and tests
the known structural zeros explicitly. Any adopted sign/root-count procedure
must reject uncertain signs, enforce bounded degree descent, and distinguish
rounding a polynomial from validating the original physical equations.
No finder is connected to the runtime at this stage.

The full Sol design is saved in
[generic-tangency/design.md](../../../../../artifacts/E04/generic-tangency/design.md).
It separates interval-coefficient positive-root isolation from an independent
midpoint-polynomial solver cross-check, and retains both half-angle charts.
The corrected bounded matrix has 21 checks: 17 smooth-success targets, three
equal-mass/axis parity-and-classification probes, and one invalid polar-radius
probe. This is a diagnostic work set; it does not replace the final E01 suite.

## Interval-isolation checkpoint

Canonical long-double and MP100 coefficient assembly both recover six positive
candidate radii and six physical lifts on the original failing epoch. This is
observed consistency, not an enumeration certificate. The natural outward-f64
coefficient implementation now contains every MP100 allowed coefficient and zero
in every forbidden structural coefficient; the MP comparison is a diagnostic
cross-check rather than the proof of containment.

The derivative-recursive isolator is still under bounded diagnostic development.
Initial failures exposed an overly strict two-sided Newton-contraction test and
missing outward rounding in auxiliary arithmetic; these are implementation
issues, not evidence that the geometry itself is degenerate. Preserve the
original strict-sign bracket when Newton contracts an enclosure, and try bounded
certified bisection before concluding that coefficient uncertainty is limiting.

If the corrected natural-f64 enclosure still cannot isolate the fixture, the
parent has authorized one next diagnostic: exact dyadic coefficient assembly
using Boost `cpp_int`, followed by adjacent-double enclosures verified by exact
comparison. This changes neither the external f64 contract nor tolerances.
It is not permission to connect an uncertified finder or to increase precision
indefinitely. Sources, commands and negative results remain in the isolated
generic-tangency artifact set. E04/E05 runtime adoption and E08 remain pending.

The corrected natural-f64 path did reach a genuine critical-value uncertainty
floor, so the exact-dyadic diagnostic was implemented. It verifies exact zero
for forbidden coefficients and exact containment by adjacent-double intervals
for allowed coefficients. These enclosures isolate six separated positive roots
on the original failing fixture (14 recursive calls; about 2,800 bisections).

Direct tan/cot-chart Krawczyk lifts initially left two endpoint widths just above
the unchanged budget. Source review located the floor in interval evaluation of
the fixed center residual, not the whole-box Jacobian. Reusing exact-dyadic
arithmetic for center-point P/Pt and analytic derivatives, while retaining the
f64 whole-box derivative intervals, reduced all six radial widths below budget
(the two formerly failing widths became about 1.8e-15 and 3.1e-15).

This is fixture-level enumeration/lift progress, not generic acceptance. Final
review still must close per-candidate event identity, physical/topological
classification, and use of a representative inside the certified endpoint box.
The provisional coefficient/isolation review is in
[exact-dyadic-provisional-review.md](../../../../../artifacts/E04/generic-tangency/exact-dyadic-provisional-review.md).
Raw Vieta reconstruction is now diagnostic only: comparing it to coefficient
assembly uncertainty alone omits root-solver and reconstruction rounding errors.
The completeness argument remains the exact-coefficient enclosure and recursive
interval isolation, not that floating-point reconstruction.

## Reviewed fixture closure and generic-core preflight

The rounded-sx follow-up is reviewed PASS for the limited diagnostic scope:
source SHA-256 `2c42ac128fd7c09557973c8546ece6d5527bd01a6198a8203802fced9bcd724b`,
16 focused units, six isolated roots/lifts, and all 15 MP H14 coefficients inside
the exact-dyadic coefficient enclosures. See
[rounded-sx-results.md](../../../../../artifacts/E04/generic-tangency/rounded-sx-results.md).
The previous raw-operands dyadic probe had a different intermediate-rounding
boundary and is retained as a separate feasibility result, not a certificate
for the native rounded-shift model.

The next authorized implementation is a generic finder core in the E04 task
worktree, still based on clean `b639b11`. Before wiring it into primal/Jet or
FFI, run all 21 bounded checks through the core. Keep the legacy default intact;
use an explicit, default-off CMake feature for the new Boost-dependent core.
Required smooth failures trigger diagnosis, not case replacement or tolerance
changes. Production adoption still requires shared binary64 geometry primitives,
physical pole/original residual and scaled IFT gates, and event-tagged support.

The accepted angular-coverage design uses a simple positive discriminant root
plus one strict Krawczyk lift in the corresponding U box. Two double roots or
a triple root make every coefficient derivative of the quartic discriminant
zero, contradicting `D'(R)=2*R^5*H'(R^2) != 0`; a nonreal double root would
also require its conjugate. The implementation must retain the projective
tan/cot coverage and all prerequisites, not turn GSL candidate counts into a
completeness test. The detailed design and symbolic check are saved in
[production-readiness-design.md](../../../../../artifacts/E04/generic-tangency/production-readiness-design.md).

The E01 domain requires strictly positive separation, mass ratio and radius.
The new policy will reject nonpositive inputs. Review found a legacy
negative-separation value/Jet normalization discrepancy; it is outside this M1
domain and is recorded rather than silently folded into the new work. Test
shared primitives bitwise for both q branches in the positive domain and test
new-policy rejection separately. Integration binaries and the lock remain fixed.

### Porting checkpoint: unaccepted draft rejected

The first core scaffold compiled, but did not implement enumeration. A later
draft replaced the reviewed exact/interval path with long-double convolution,
midpoint roots and manually sized boxes. The parent rejected and stopped that
draft. Its all-case `discriminant_structure_failure` is not a test result for
the accepted generic method; it repeats the already known floating structural-
zero problem. No such box is an accepted certificate, and the draft was not
committed or installed.

The work is now split at a narrower interface: Sol/high owns a faithful port
of the reviewed exact-Dyadic, interval-isolation and exact-center Krawczyk
kernel from the rounded-sx probe. Kernel enumeration/lift success will be
reported separately from a full plan, which must remain fail-closed while
physical/scaled-IFT/topology gates are pending. The former Terra writers are
stopped; only the numerical-port owner may edit the task's new core files.
Independent review will follow the port; it is not self-approved by its author.

The faithful port is now implemented as local E04 commit `2f6acd0`, with
regular5 returning six certified numerical events and the 16 arithmetic
checks plus invalid-input tests passing. The new numerical API is separate
from `find_critical_events`, which still returns false with explicit pending
physical/scaled-IFT/topology/band gates. See
[numerical-core-port-results.md](../../../../../artifacts/E04/generic-tangency/numerical-core-port-results.md).
An independent Sol/high review of the frozen commit and a separate Terra
numerical-only 21-case harness are in progress. The kernel author is no longer
writing the core; the harness owner may change only its new test and CMake
entry. A numerical-only case result is not full finder or M1 acceptance.

### Corrected matrix and duplicate-lift diagnosis

The clean task HEAD is `0de51f7334aa27766bc08a3dff15c0d288833516`.
Core SHA-256 remains
`5250358f8e131f662fddeb4723021eaf8fadd44ec86ee5f66a4ac6c660b130b4`.
The corrected harness passes 7/17 required smooth rows and 7/20 geometry rows
overall. Failure counts are six ambiguous lifts, three unlifted candidates,
two interval-Newton no-contraction and two critical-value enclosures containing
zero. The separate R=0 legacy boundary probe rejects a lens-pole crossing.
LD-labelled rows exercise geometry only, not limb-darkening weights.

The original matrix passed public q directly for signed-u0 rows and its 9/20
result is invalid; the corrected formal log uses native q=10 and all logged
geometry inputs have been checked against the JSON matrix. See
[matrix results](../../../../../artifacts/E04/generic-tangency/numerical-matrix-results.md).
Temporary observation-only instrumentation found identical tan boxes for
regular_2/regular_4 and reciprocal tan/cot hits at the same candidate for
q_exchange_low. The instrumentation was removed and the core hash restored.
See [lift hits](../../../../../artifacts/E04/generic-tangency/numerical-matrix-lift-hits.log);
instrumented timing is not a performance comparison. This is evidence for a
duplicate-representation failure mechanism, not yet an implemented or reviewed
event-identity rule. Never merge merely by a radius tolerance.

Independent Sol review of frozen `2f6acd0` is running after two capacity errors.
Resolve certification findings first, then implement certified event identity,
diagnose remaining required-case failures and rerun the unchanged matrix.
Physical/IFT/topology/support gates and primal/Jet/FFI/E05 connection remain
subsequent work; installed runtime and validated lock are unchanged.

Independent numerical-port review has now completed with REQUIRED CHANGES:
outward Krawczyk displacement subtraction and whole `Rbox^2 subset Ubox`
certification are missing. Regular5 reproduction still passes, but is not a
regression for these boundaries. See
[independent review](../../../../../artifacts/E04/generic-tangency/numerical-core-independent-review.md).
A bounded Terra follow-up owns only these two fixes and focused regressions,
followed by the unchanged matrix; duplicate-lift handling remains separate.

### Reviewed certificate fixes and next implementation boundary

Both findings are closed by local commit
`d8e0a3ec42de7a1b1d3be698c11228e3de01aacf`; core SHA-256
`8777df20e961c2b66bc94132884013393939c445dc6c7b2c60aa62b86cd1b941`.
Independent limited re-review is PASS, recorded in the review addendum.
Outward displacement and full positive Rbox-square containment are required
before accepting a lift. Exact-Dyadic subtraction and radius-boundary tests
exercise the formerly missing conditions, with a positive containment control.
Independent focused rebuild/run returns six events and zero failures; the
corrected matrix remains unchanged at 7/20 (7/17 required smooth). See
[focused log](../../../../../artifacts/E04/generic-tangency/krawczyk-containment-fix-focused.log),
[matrix log](../../../../../artifacts/E04/generic-tangency/krawczyk-containment-fix-matrix.log),
and [parent exact checks](../../../../../artifacts/E04/generic-tangency/krawczyk-containment-parent-check.md).

Next bounded implementation: certified duplicate identity within one immutable
candidate, following
[identity design](../../../../../artifacts/E04/generic-tangency/numerical-core-duplicate-identity-design.md).
Retain the simple-root and strict-lift prerequisites, compare boxes in a common
projective chart using outward reciprocal when valid, require nonempty global
intersection, and retain one original certified box. Do not merge by midpoint
epsilon, across candidate IDs, or through a zero-containing reciprocal divisor.
Add positive and negative identity tests before rerunning the unchanged matrix.
Then diagnose remaining unlifted/low-q rows before any full-plan connection.
The task checkout is clean; installed binaries and validated lock are unchanged.

### Duplicate identity continuation (2026-09-07)

The user authorized the next bounded step. An internal consistency helper now
requires the same candidate ID and U box, a global radius/chart intersection
(outward reciprocal for mixed tan/cot), and preserves one original certified
report. Its prerequisites remain simple-root isolation, strict Krawczyk lifting,
and whole positive radius-square containment. Source SHA pending independent
review is `955b232d9de6520f4c05aa8d737cf06549f6319bb617ca11c388a25a74ccfe8c`.

The unchanged matrix improves from 7/17 to 11/17 required smooth rows (11/20
overall): regular_2, regular_4, signed_u0_1 and signed_u0_3 now pass. All input
fields match the prior formal matrix and no previously successful row regresses.
Both q-exchange rows now reach a later unlifted candidate; three LD-labelled
geometry rows remain unlifted and low_q_close remains no-contraction. Equal-axis
classification rows remain fail-closed. This is numerical-only evidence;
full-finder gates and integration remain pending. See
[identity results](../../../../../artifacts/E04/generic-tangency/duplicate-identity-results.md).

Independent review is in progress. A separate temporary-source diagnostic is
authorized to locate the unlifted rejection stages without editing the frozen
task source or changing thresholds. It must not be used as production evidence
or as a timing comparison.

Identity commit `f668df74ca5112725e7ab302791eecef18d5fe0f` is independently
reviewed PASS for this limited change; see
[review](../../../../../artifacts/E04/generic-tangency/duplicate-identity-independent-review.md).
Isolated stage instrumentation found that q-exchange candidate 5 and LD
geometry candidate 2 have plausible polished seeds just outside their certified
U boxes and reject before Krawczyk. See
[stage diagnosis](../../../../../artifacts/E04/generic-tangency/unlifted-stage-diagnosis-results.md).
The next approved bounded change is seed-only exact-center Newton evaluation:
use the existing exact-Dyadic polynomial's f/ft/fr/ftr/ftt enclosures and their
binary64 midpoints for the noncertifying proposer. All iteration, determinant,
convergence, residual and acceptance thresholds, initial U-midpoint radius,
strict Krawczyk and whole-square containment gates must remain unchanged.
No Ubox widening or clamping is authorized. Its results require separate review.

The seed-only change now has independent limited review PASS at core SHA
`5cdc0b1e8460470855dbfee3b38656ff6596b54f2e80685075bcdf93a0810237`.
The unchanged matrix passes 16/17 smooth rows (16/20 overall); q-exchange rows
return ten events each and the shared LD geometry returns six. Parent comparison
confirms unchanged inputs and no previously successful row regresses. See
[seed review](../../../../../artifacts/E04/generic-tangency/exact-center-seed-independent-review.md).
Explicit focused assertions for these recovered cases are being added because
the broad observational matrix intentionally returns exit zero on row failures.

Isolated diagnosis of the remaining low-q row locates a degree-14 interval
Newton step with a zero-free derivative enclosure but a cancellation-broadened
P(mid) interval: Newton contains the entire original box and cannot contract.
This is not evidence of a zero derivative and does not authorize accepting
noncontraction. See
[low-q diagnosis](../../../../../artifacts/E04/generic-tangency/low-q-isolation-stage-results.md).
Any next exact-center root-isolation change requires a separate numerical
design/review; no acceptance rule has been relaxed.

Seed fix and focused assertions are saved at `587aaef`. The exact same focused
test fails against isolated identity-only `f668df7` (six assertion failures;
5/5/2 events) and passes on the seed fix (10/10/6 events). See
[regression proof](../../../../../artifacts/E04/generic-tangency/exact-center-seed-final-regressions.md).
The next bounded root-Newton design is now approved:
[exact-center design](../../../../../artifacts/E04/generic-tangency/low-q-exact-center-design.md).
Implementation carries a mandatory exact polynomial alongside each interval
polynomial through derivative recursion, verifies exact coefficient membership,
and changes only the Newton point numerator to an outward enclosure of exact
evaluation. Whole-box derivative and actual contraction requirements remain.
This work is not yet accepted; the installed runtime/validated lock are fixed.

The bounded low-q exact-Newton-center draft is **not adopted**. Its synthetic
paired-polynomial checks pass and low-q advances past the old noncontraction
stage, but the unchanged matrix regresses from 16/20 to 0/20; focused tests have
ten failures. Draft SHA is
`4efb92dcf78b6701c8b8285d370cbecdc2f8c27a1c541f87211cc9c128186bd4`.
See [draft results](../../../../../artifacts/E04/generic-tangency/low-q-exact-center-results.md).
The narrower root boxes and subsequent unlifted reports suggest a root/lift
resolution interaction; the exact rejection stage must be established before
calling that a causal proof. Four angular candidates attempted before the first
failure do not establish missing angular coverage. Preserve the draft as an
artifact and restore approved `587aaef`, then re-establish its 16/20 result.
Do not loosen linkage or widen boxes to hide the regression. The next work is a
bounded root/lift coupling diagnosis and reviewed design, not production wiring.

Restoration is verified: clean task HEAD
`587aaef4ceb163e29e4a022cc55de3dc15547a99`, core SHA
`5cdc0b1e8460470855dbfee3b38656ff6596b54f2e80685075bcdf93a0810237`.
Parent reran the approved focused and matrix executables with OMP_NUM_THREADS=1:
zero focused failures, 16/20 overall successes and collapsed-radius rejection.
The unaccepted draft is retained as
[source artifact](../../../../../artifacts/E04/generic-tangency/low-q-exact-center-unaccepted-core.cpp).
Independent bounded disposition agrees to reject it; see
[next diagnostic boundary](../../../../../artifacts/E04/generic-tangency/low-q-exact-center-disposition.md).
On resume, instrument the preserved draft only and distinguish pre-U/P/Pt,
strict Krawczyk, and full radius-square containment rejection with candidate
provenance. Do not restart from the rejected draft as accepted code. No new
physical/full-plan integration or installed-runtime update occurred.
