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
