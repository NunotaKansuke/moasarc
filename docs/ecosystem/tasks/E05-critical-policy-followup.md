# E05 follow-up after critical-event backend acceptance

Status: completed locally on 2026-09-07 by the primary agent alone.
The 2026-09-08 user-requested reporting contract and carrier repair supersede
the runtime pins below: current MOASARC `9b38cd2`, lcbinint `6769a6c`,
autodiff-vbm `83ac18e`; 96 integration tests passed, 4 xfailed. See the M1
results report for the subsequent HMC disposition.
E04 initial `b378925` was integrated as `53b4610`; the subsequent global
radial substitution `b46f5b0` is integrated as `d8d9607`, with the critical-event
runtime rebuilt and the same combination suite rerun. E05 follow-up
`59635d2` is integrated as `6c0ae21`; both task and
integration full MOASARC suites pass 90 tests with 4 explicit xfails.
See E05.md and artifacts/E04/generic-tangency/solo-integration-validation.md.
The requirements below are retained as the acceptance checklist, not pending
instructions. E08 is now the remaining bounded validation step.

Verified E05 worktree: `tasks/E05/moasarc`, branch
`eco-system/05-engine-adapters`, code commit
`6c0d639fca28d800cbf40932f98994c1e034ca98`. Its reviewed adapter and common
jitted trajectory are retained; this ticket is a limited policy-dependency
update, not an adapter rewrite.

## Required implementation once E04 is reviewed

1. Freeze the accepted E04 source SHA, build flags, actual extension path,
   SHA-256 and ELF build ID before running adapter tests. Use a new process
   and verify imports; the integration editable hook must not silently select
   the old native artifact.
2. In `python/moasarc/engines.py::_resolve_plan`, resolve both explicit-M1
   aliases to the reviewed critical-event policy. The planned name is
   `algebraic-critical-events-v2`; use the actual reviewed backend identifier,
   not a claim that the backend has already implemented it. Keep unsupported
   policies fail-closed and preserve the unselected legacy public path.
3. In the lcbinint branch of `_native`, replace the hardcoded
   `algebraic-forced-finite-v1` argument with the resolved immutable plan's
   native policy. Ordinary and Jacobian calls must use the same resolved
   policy, fixed mask, tolerances and fixed limb-darkening coefficients.
4. Retain source/native provenance in the plan hash. Ordinary and tight
   reference aliases may share the numerical algorithm, but their distinct
   tolerances must still produce distinct plan hashes.

## Limited acceptance and handoff

- Run the existing E01/E05 value/JVP, gradient-reference, geometry/q-exchange,
  strict-failure, and metadata tests against the accepted backend combination.
- Preserve eager/JIT/JVP/aux primal identity and the common trajectory kernel;
  verify actual lowered/native call counts at N=1, 5 and 257.
- Do not hide a failed lcbinint epoch with a cross-engine fallback inside the
  traced target. Unknown total work remains unavailable, not zero or a partial
  counter presented as complete.
- Review only these dependency/dispatch changes and their affected tests,
  then integrate E04 and E05 into the dedicated integration branches, rebuild
  the dedicated runtime and update the verified lock only after combination
  tests pass.

E08 remains the subsequent bounded synthetic posterior, reference-gradient
and short-HMC check with the already accepted proper-prior contract. This
ticket does not authorize production-prior choices, publication or M2/M3.
