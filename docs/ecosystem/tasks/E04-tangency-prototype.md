# E04 bounded internal-tangency prototype

User authorization: 2026-09-07, explicit approval to proceed with the proposed
internal-tangency-preserving integration prototype. This does not authorize
unrelated M2/M3 work, production deployment, or remote publication.

## Fixed baseline and ownership

- Host: `rogue1`.
- Read-only baseline / dedicated task checkout:
  `/rogue1_8/nunota/moasarc-ecosystem/tasks/E04/lcbinint`, clean
  `b639b11fd553862f08636d1d8d7bccae38cf2367`.
- Implementation: existing Terra/high E04 owner, isolated `/tmp` copy/build.
- Numerical design/review: existing Sol/high reviewer, read-only.
- Management records: parent only. Integration runtime/lock stay unchanged
  until a reviewed implementation passes the required acceptance layers.

## Question and bounded experiment

At the existing fifth regular-uniform epoch, determine whether omitted
internal radial tangencies account for the non-convergent Jacobian:

```text
native (x, y, rho, q, s) =
(.0555363373628048, .22652972262448196, .01, 10, 1.2)
c=d=0; value_atol=value_rtol=1e-4; gradient_atol=3e-4
```

1. Identify concrete `(R*, theta*)` satisfying `F=F_theta=0`; record residuals,
   adjacent interval topology, and search/deduplication limits.
2. Retain those events as moving sub-band endpoints and use their identified
   tangency angles in endpoint IFT. Keep shared forward/Jacobian selection.
3. Compare at the existing panel cap 64 with the reviewed baseline, including
   value, all five Jacobian columns, normalized absolute K/G estimate, work,
   and warm timing. Preserve the non-finite-estimator fail-closed guard.
4. Check an independent tight VBM reference and multiple finite-difference
   steps; nearby perturbations and the other regular epochs are required
   before claiming that an improvement generalizes beyond one input.

Do not hard-code a fixture's event list into an accepted runtime. A grid or
multi-start search is a discovery prototype, not proof that all critical
events have been found. Simultaneous/degenerate events require explicit
classification rather than silent finite certification.

## Acceptance and stopping conditions

The E01 value and absolute-gradient budgets are unchanged. Do not accept a
larger cap alone, loosen tolerances, omit failed epochs, or introduce traced
cross-engine fallback. A successful single-epoch experiment is not M1
acceptance. Stop the implementation loop after two cause-based attempts
without progress and return source changes, evidence, and the unresolved
mechanism for review.

Build with `-j2`; CPU/f64, `OMP_NUM_THREADS=1`. Use the dedicated integration
Python only as an interpreter; do not overwrite its installed native library.
Verify actual import/shared-library paths and hashes for every native probe.

Artifacts: `/rogue1_8/nunota/moasarc-ecosystem/artifacts/E04/tangency-prototype/`.
Save the prototype source/patch, exact commands, baseline and candidate
identity, event list, finite-difference table, work counts, and timing
boundaries. Distinguish observed improvement, inferred cause, incomplete
coverage, and production readiness in the result.

## First observed result

The corrected locator finds four tangencies in the existing main band:

| radius | angle (radians) | support change |
| ---: | ---: | --- |
| 1.4529825909750407 | 5.6475272508824172 | empty to active |
| 1.5287932493964889 | 5.6857858511673003 | active to empty |
| 1.5576429499574787 | 0.7771869568255851 | empty to active |
| 1.6179400889924307 | 0.7438205668591829 | active to empty |

Residuals satisfy `abs(F)<=1.8e-14`, `abs(F_theta)<=2.5e-14` with
coefficient scale 25.2–42.2. A 513-point topology scan independently shows
`2 roots / 1 interval -> 0 / 0 -> 2 / 1`. Thus this epoch contains an actual
empty gap inside the exported band, not only a possible hidden overlapping
component event. The exponentially growing global support search can step
over such a gap; adaptive value integration and fixed-panel Jet reconstruction
then see the omitted interior endpoints differently.

An initial zero-event locator result is invalid: its prototype Newton radial
numerator incorrectly used `F_theta*F_Rtheta` in place of `F_theta^2`.
That implementation error was corrected, and both known outer endpoints
were recovered as positive controls before using the four-event result.
No numerical acceptance is based on the initial result. Splitting the two
active sub-bands with retained endpoint angles is now the bounded next test.

## Valid Jet-only split: causal improvement, not full acceptance

After retaining the separate small image band and splitting only the main
band, the cap-64 probe was independently rerun by the parent and reported:

Configuration caveat: this initial C++ probe explicitly set `rtol=1e-4` but
inherited `atol=1e-8` from the settings default. Its numbers are diagnostic,
not the final matched `atol=rtol=1e-4` comparison. Both tolerances are being
set explicitly for the final baseline/candidate and native ABI checks.

```text
A = 4.5021153166659058
J = [8.9713735148342515, -20.010292731634383,
     0.47846168119818067, 0.033398310173847659,
     -1.5184201505216151]
absolute K/G = 2.9786427257483261e-6
value_error = 8.189502641880661e-4
```

The value is approximately `9.8e-10` from the independent tight VBM
reference; the absolute K/G estimate is below `3e-4`. Nevertheless the value
certificate remains over budget because it conservatively includes the
disagreement with the still-unsplit adaptive primal. This is an observed
improvement of the Jet reconstruction, not a fully certified curve.

The next bounded experiment supplies the same retained split support to
both adaptive primal and Jet reconstruction, keeping the existing error
formula and budgets. It remains a fixture-local, macro-gated prototype.
Finite-difference perturbations must remain inside its explicitly stated
neighborhood; crossing a prototype dispatch boundary is not evidence of a
physical topology transition.

## Shared-support prototype: matched native result

The second prototype passes the same frozen split support to the adaptive
primal and Jet reconstruction. With **both** native tolerances explicitly
`1e-4`, `gradient_atol=3e-4`, and cap 64, it reports:

```text
A = 4.5021153166659058
value_error = 7.4730523529471652e-8
absolute K/G = 2.9786667560260938e-6
strict and non-strict native status = 0
J = [8.9713735150054141, -20.010292731655866,
     0.4784616811871954, 0.033398310173861599,
     -1.5184201504973827]
```

The independently regenerated VBM value is `4.50211531664713`
(`1.88e-11` difference). After the documented coordinate conversion, the
largest absolute discrepancy against its four centered-difference widths is
`1.38e-8` across all five geometry derivatives in the final regenerated
reference. This is separate from the
native K/G estimate. Four nearby x/y perturbations also return strict status
0; the other four regular epochs are bitwise unchanged in value and Jacobian
against the macro-OFF baseline. These are local validation results, not
general event-discovery coverage.

The native prototype SHA-256 is
`e0ad2d2cc066ac9475557e6bdd605bcc6104e4a09025437de134c6eed0ad9ff5`.
The original task checkout remains clean at `b639b11`; no prototype code has
been merged or installed into integration. Results and reproducibility
artifacts are in
[the prototype report](../../../../../artifacts/E04/tangency-prototype/results.md).

The returned root/lens work counts cover only adaptive primal integration;
discovery, retained-event refinement, and Jet work are not included. The
single-call timing is exploratory and excludes the initial multistart scan.
No speedup or total-work reduction is claimed.

## Final review and handoff

Sol's limited numerical/source review is **PASS for the fixture-local causal
prototype**. The parent independently reran the native bit-equality assertions
and the VBM 5.5 reference generator. No blocking finding remains within this
bounded experiment. The original E04 task checkout is still clean `b639b11`,
and integration lcbinint is still `892ac5b`.

Snapshot identities:

- tracked-source patch SHA-256:
  `09f2452505595945010b6d08e09bc6437599d0d755d67ccb7c0049b24a02e769`;
- standalone locator source SHA-256:
  `e504d505cdba2ce7ace4b81aff9cbab9a0601b89ca74c47ff6f9c7775b11f3be`;
- standalone numerical probe SHA-256:
  `f166f341882372ca64846bf88196fb7293dd64a0cb7a31ad0c0e21bb89d355b6`.

The option defaults OFF, but this is not a claim that every source behavior
is unchanged: the refactor and an additional non-finite endpoint guard also
compile when OFF. The measured first-four-epoch equality and focused
regression are the stated preservation evidence.

Remaining work before an accepted generic runtime: complete event discovery
without fixture coordinates, explicit treatment of coincident/degenerate
events, and broader E01/E05 acceptance before E08. The prototype's seeded
local event refinement and neighborhood dispatch must not become an HMC
target. M1 therefore remains incomplete; this experiment resolves the local
mechanism, not generic production readiness.
