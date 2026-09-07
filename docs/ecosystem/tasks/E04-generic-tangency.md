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
