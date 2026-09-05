# M1 technical contract

Status: `specified` by E01. Implementation and numerical acceptance remain
the responsibility of E03--E08.

This document fixes the boundary between MOASARC and the two M1
magnification engines. It does not claim that the current engines already
satisfy the contract. In particular, it turns the known value/JVP mismatch
and the scalar algebraic FFI into explicit implementation failures rather than
describing their current behaviour as acceptable.

## 1. Scope and sources

M1 covers a static binary lens and one circular source. Annual or terrestrial
parallax, satellite motion, lens orbital motion, xallarap, binary sources,
triple lenses, and higher derivatives are out of scope. Time-dependent source
position and separation therefore come only from the seven public physical
parameters below. Uniform sources use autodiff-vbm; fixed linear or
square-root limb darkening uses lcbinint's algebraic-boundary route.

The contract was checked against the real call sites at MOASARC commit
`b8f985dfa87bbbb19394526044cfc88593ed392e`, autodiff-vbm commit
`9646fa379c3ff80c6636bd30ea666bc8b69f4430`, and lcbinint commit
`10504ce971c98c11d7b8630200e7be5ef185b9b1`. Relevant boundaries are
`python/moasarc/engines.py`, `autodiff_vbm/core.py` and `_kernel.py`, and
`lcbinint/__init__.py`, `jax_backend.py`, `cpp_backend.py`,
`bind_jax_ir.cpp`, and `algebraic_boundary_autodiff.*`. The review evidence
is the Git `HEAD` version of
`/rogue1_8/nunota/autodiff-vbm/docs/ecosystem-review-20260905.md`; the dirty
working-tree edit to that file is not an input.

## 2. Public physical convention

The ordered public parameter vector for a static M1 curve is

```text
theta_phys = [t0, tE, u0, alpha, s, q, rho]
```

All seven entries and all epochs must be finite; `tE`, `s`, `q`, and `rho`
must be strictly positive. `t0`, `tE`, and `times` use the same day unit;
`alpha` is in radians; `s`, `u0`, and `rho` are in total-mass Einstein-radius
units. `u0` is signed and must never be replaced by `abs(u0)` in an adapter.
`alpha` is periodic, but the M1 engine boundary accepts the supplied real
value and evaluates sine/cosine without wrapping it.

Let

```text
tau = (time - t0) / tE
x_vbm =  u0*sin(alpha) - tau*cos(alpha)
y_vbm = -u0*cos(alpha) - tau*sin(alpha)
```

The public binary has total mass one, left lens mass `1/(1+q)` at
`-q*s/(1+q)`, and right lens mass `q/(1+q)` at `s/(1+q)`. Thus `q` is the
right-to-left mass ratio in this oriented centre-of-mass frame. The source
coordinate `(x_vbm, y_vbm)` is the MOASARC public physical coordinate.

The label-exchange symmetry is

```text
(q, x_vbm, y_vbm) <-> (1/q, -x_vbm, y_vbm).
```

Away from `q=1`, the corresponding low-level derivative identities are

```text
A_x(q,x,y)   = -A_x(1/q,-x,y)
A_y(q,x,y)   =  A_y(1/q,-x,y)
A_rho(q,x,y) =  A_rho(1/q,-x,y)
A_s(q,x,y)   =  A_s(1/q,-x,y)
A_q(q,x,y)   = -A_q(1/q,-x,y) / q^2
```

It is a lens-label exchange, not permission to drop the sign of `u0`.
`q == 1` is a discrete canonicalisation boundary: value symmetry is tested
there, but E01 does not certify a derivative through the label-selection
branch exactly at `q == 1`.

### Engine packing

MOASARC alone owns the conversion from the public convention to an engine's
native convention. Engines do not receive an ambiguously named `x`, `y`, or
`q` from the public API.

| engine boundary | packed source coordinates | packed mass ratio | notes |
| --- | --- | --- | --- |
| autodiff-vbm public kernel | `(x_vbm, y_vbm)` | `q` | `_kernel.py` canonicalises `q>1` to `(-x_vbm, y_vbm, 1/q)` before native entry; its chain rule is part of the JVP |
| lcbinint algebraic native geometry | `(-x_vbm, -y_vbm)` | `1/q` | this is the existing `coordinates="vbm"` mapping plus lcbinint's reciprocal native mass-ratio convention; the reciprocal and both signs must remain visible in adapter tests |

For the review counterexample (`t0=0`, `tE=1`, `time=0.005`, `u0=-0.01`,
`alpha=0`, `s=0.9`, `q=0.001`, `rho=0.01`), the exact packs are
`(-0.005, 0.01, 0.001)` for autodiff-vbm and
`(0.005, -0.01, 1000)` for lcbinint, with `s` and `rho` unchanged.

## 3. Shapes, dtypes, and order

M1 is CPU/f64 only and requires JAX x64. Adapters promote real numeric public
inputs to float64 and must not silently downcast; every buffer and result at
the native boundary is float64. Before native entry:

- `times`, `source_x`, `source_y`, and `separation` have shape `(N,)` and
  dtype `float64`; `N >= 1` and `separation` is explicitly broadcast even for
  a static lens.
- `rho`, `q`, `value_atol`, `value_rtol`, and `gradient_atol` are rank-zero
  `float64`; lcbinint additionally receives rank-zero `float64` `c` and `d`.
- `finite_mask` has shape `(N,)`, dtype `bool`; `strict` is a rank-zero flag.
- magnification, value-error and gradient-error outputs have shape `(N,)`,
  dtype `float64`; status/method/refinement and work counters are integer
  arrays with a documented width.

The canonical low-level geometry order is

```text
geom = [source_x, source_y, rho, q_native, separation]
J_geom.shape == (N, 5)
```

Autodiff-vbm already uses this order. The current experimental lcbinint FFI
exports `[source_x, source_y, separation, mass_ratio, source_radius]`; its M1
wrapper must reorder to `geom` before exposing or contracting the row.

After the coordinate and trajectory chain rule, a diagnostic public curve
Jacobian uses

```text
J_phys order = [t0, tE, u0, alpha, s, q, rho]
J_phys.shape == (N, 7)
```

For independent physical variables, the trajectory part of that chain rule is

```text
dx/dt0 = cos(alpha)/tE       dy/dt0 = sin(alpha)/tE
dx/dtE = tau*cos(alpha)/tE   dy/dtE = tau*sin(alpha)/tE
dx/du0 = sin(alpha)          dy/du0 = -cos(alpha)
dx/dalpha = u0*cos(alpha) + tau*sin(alpha)
dy/dalpha = u0*sin(alpha) - tau*cos(alpha)
```

The lcbinint pack contributes signs `d(x_native,y_native)/d(x,y)=(-1,-1)`
and `dq_native/dq=-1/q^2`. The autodiff-vbm `q>1` canonicalisation likewise
contributes its reflection and reciprocal chain factors; neither may be
applied only to the primal.

Named MOASARC model mappings remain the ordinary public API. Ordered arrays
are diagnostic/test surfaces and must carry the order in metadata.

Concrete eager inputs outside these ranks/shapes or physical domains raise
`TypeError`/`ValueError` before native execution. Invalid traced inputs return
`INVALID_INPUT` with NaN value and Jacobian; they must not be evaluated as a
different valid physical model.

## 4. EvaluationPlan defines the numerical target

Every compiled M1 curve has an immutable, serialisable `EvaluationPlan`. At a
minimum its identity contains:

```text
engine_id, integrator_id, engine_commit/build_id,
coordinate_contract="moasarc-vbm-com-v1",
value_atol, value_rtol, gradient_atol,
finite_mask, refinement_policy_id, fallback_policy_id,
strict, fixed_limb_darkening=(c,d), dtype="float64"
```

Unset backend defaults may be materialised while building the plan, but a
compiled/certified run must record their numeric values and policy IDs. E01
does not select production values for these fields. The fixture plan in the
E01 task sheet uses explicit values only.

For epoch `i`, the value budget is

```text
B_value[i] = value_atol + value_rtol * max(1, abs(A_reference[i])).
```

`value_error[i]` estimates or bounds error in magnification. It is not a
gradient certificate. `gradient_error[i]` is the engine's documented error
estimate for the five-component geometry Jacobian and is compared with the
independent absolute `gradient_atol`. A finite Jacobian is not synonymous
with certification. An engine that cannot estimate one of these quantities
returns NaN for the estimate and a status saying that the quantity is
unavailable; it must not report zero.

Refinement is native and batch-internal. Its maximum levels, minimum
tolerance, stopping rule, and whether accepted support is reused are identified
by `refinement_policy_id`. A tighter gradient request may select finer
support, but then the ordinary value path for that same plan must select the
same final support. Changing a tolerance, mask, refinement policy, fallback
policy, LD coefficients, or strictness creates a different plan/target and
requires a new compile/warmup.

## 5. One target for ordinary value and JVP primal

For fixed `(theta_phys, times, EvaluationPlan)`, define `A_plan` as the values
obtained from the plan's final selected support and method. All of these must
return `A_plan`:

1. eager ordinary evaluation;
2. jitted ordinary evaluation;
3. the primal returned by `jax.jvp` in every supported direction;
4. the auxiliary `A_plan` returned by `jax.value_and_grad(..., has_aux=True)`;
5. the diagnostic value paired with `J_geom`.

The scalar likelihood is not itself a curve-value surface in this list.  For
one identical scalar likelihood function, its ordinary value and the scalar
value returned by `jax.value_and_grad` must instead agree to a documented
float64 reduction tolerance (ULP/relative, allowing JAX reduction fusion).
Its gradient is checked against the separate reference-gradient contract; a
scalar equality is not evidence that the curve Jacobian is certified.

The forward and value/Jacobian native handlers therefore use the same driver,
refinement decision, reconstruction, and fallback selection. A forward
handler may skip Jet arithmetic only after the final support is fixed; it may
not use a coarser value solve. The normal/JVP primal fixture requires
bit-for-bit `float64` equality. This identity is necessary but not sufficient:
reference value and gradient checks in section 10 are independent acceptance
tests.

The known autodiff-vbm point
`s=.9, q=.001, rho=.01, x_vbm=-.005, y_vbm=.01` at
`value_atol=value_rtol=.001` currently differs by about `8.529e-3` between
ordinary and JVP primal. It is a mandatory failing fixture before E03 and a
mandatory passing fixture after E03. Merely making both paths use the same
area formula without sharing the final refinement target does not pass.

## 6. Native epoch-batch ABI and call count

Both M1 engines expose versioned CPU FFI targets for a full curve. The logical
ABI is:

```text
forward_f64_v1(
  source_x[N], source_y[N], separation[N], rho, q_native,
  finite_mask[N], c, d, value_atol, value_rtol, gradient_atol,
  refinement_policy, fallback_policy, strict
) -> (A[N], value_error[N], status[N], method[N], diagnostics[N,K])

value_jacobian_f64_v1(same inputs)
  -> (A[N], J_geom[N,5], value_error[N], gradient_error[N],
      status[N], method[N], diagnostics[N,K])
```

Autodiff-vbm requires `c=d=0`; lcbinint consumes fixed `c,d`. An implementation
may use attributes for static plan fields, but their values remain part of the
plan identity. Buffer order, dtype, shape, and semantic outputs cannot be
changed without a target-version bump.

One ordinary curve evaluation issues exactly one `forward` native custom call.
One JVP/value-and-gradient curve evaluation issues exactly one
`value_jacobian` native custom call. There are no Python callbacks, scalar FFI
calls, `vmap_method="sequential"`, or per-epoch magnifier constructions on this
path. Local adaptive work remains inside that one call. Compilation and
diagnostic metadata queries are not counted. M1 requires epoch batching; a
second native batch dimension over independent parameter rows is not required.

Call-count acceptance uses native counters plus lowered-JAX inspection: for
`N in {1,5,257}`, counts stay `(forward=1,jacobian=0)` for ordinary evaluation
and `(forward=0,jacobian=1)` for JVP, independent of `N`.

## 7. Limb darkening

The M1 brightness profile is

```text
I(mu) proportional to 1 - c*(1-mu) - d*(1-sqrt(mu)).
```

`c,d` are finite, fixed dataset configuration in M1, are recorded in the plan,
and are identical in the ordinary and JVP calls. The production-valid domain
for sampled or event-specific coefficients is not selected by E01; E06 or a
later scientific decision must supply it.

The M1 Jacobian contains only the five geometry columns. Nonzero tangents in
`c` or `d` are unsupported and must raise `NotImplementedError` (or be excluded
as static nondifferentiable arguments) at trace time. Returning a zero tangent
is a contract violation. A future moment ABI may add `dA/dc,dA/dd` with a new
version; it must not silently change the v1 column order.

## 8. Mask and fallback

`finite_mask` is selected before production tracing and is immutable over an
HMC warmup/production run. `True` requests the plan's finite-source method;
`False` requests its analytic point-source method. `None` or an adaptive
parameter-dependent point/finite switch is allowed only for prediction or
pilot discovery, not for an M1 HMC target. A mask learned from pilot samples
is frozen before recompilation; discovery during production requires a new
plan and warmup, never an in-place update.

Fallback is an explicit ordered policy in the plan. `none` and any supported
same-engine method ladder have distinct IDs. Point-source evaluation is not a
fallback for an epoch whose `finite_mask` is true. Cross-engine fallback is
not permitted inside a traced M1 target. Whichever method is selected by a
declared fallback must be used by both the forward and Jacobian handlers and
reported per epoch.

Value failure always fails closed: status is non-success and magnification and
Jacobian are NaN. Gradient failure has two modes:

- strict: a finite value may be retained for diagnostics, but an uncertified
  Jacobian row is NaN and status is `GRAD_UNCERTIFIED` or a more specific
  failure;
- non-strict: a finite best-effort row may be returned with the same non-success
  status and measured `gradient_error`; it must never be relabelled certified.
  If no finite row exists, it is NaN.

E01 defines both behaviours but does not choose the production default.
Production use of non-strict results requires an explicit later acceptance
decision based on failure rate, reference log-density/gradient error, and HMC
diagnostics. Strictness is therefore always materialised in the plan.

## 9. Required diagnostics

The pull diagnostics for one compiled curve include:

- engine/integrator ID, source commit and native build ID, ABI version, plan
  hash, dtype and coordinate convention;
- public and geometry parameter orders and fixed `c,d`;
- one per-epoch status and selected method, value/gradient error, refinement
  levels, fallback use, and at least root-solve and lens-evaluation work counts
  when the engine can measure them;
- aggregate counts of point, finite, fallback, value-failed,
  gradient-uncertified and invalid epochs, plus worst finite value and gradient
  errors;
- forward and value/Jacobian native call counts.

Unknown error/work fields are NaN or an explicit `UNAVAILABLE` sentinel, never
zero. Diagnostics are retrieved outside the hot JAX epoch loop; there is no
per-epoch host callback. Existing engine names alone (`"vbm"`, `"lcbinint"`)
are insufficient provenance.

Minimum status classes are `OK`, `INVALID_INPUT`, `VALUE_UNCERTIFIED`,
`GRAD_UNCERTIFIED`, `ROOT_FAILURE`, `CAPACITY_EXCEEDED`, and
`FALLBACK_EXHAUSTED`. Engines may add stable more-specific codes.

## 10. Reproducible fixture acceptance

The implementation fixture and commands are specified in
`docs/ecosystem/tasks/E01.md`. Its required acceptance layers are:

1. coordinate packs, q exchange and signed-u0 cases: exact formulas above,
   `float64`, with at most two ulps for trigonometric results;
2. shapes, dtype, column order and invalid-input behaviour: exact;
3. scalar-versus-native-batch values and Jacobians: scaled difference
   `abs(delta)/max(1,abs(reference)) <= 2e-12`, identical status/method;
4. ordinary/JIT/JVP/value-and-grad primals: bit-for-bit equal under one plan;
5. plan value versus same-engine tight reference: each epoch satisfies
   `abs(delta) <= B_value`; the fixture's tight reference uses
   `value_atol=value_rtol=1e-8` and no looser fallback;
6. public physical gradients against a stable multi-step centred-difference
   plateau from the tight reference: for certified smooth cases,
   `abs(g-g_fd) <= 3e-4*max(1,abs(g_fd))`; the result must be stable at two
   adjacent accepted step sizes within the same bound;
7. regular uniform cross-engine values at the existing five-epoch case:
   `rtol=3e-5, atol=8e-5`; this is a parity check, not an oracle;
8. call counts satisfy section 6 and all nonzero `c,d` tangent probes refuse
   rather than returning zero.

Finite differences are evaluated at several relative step sizes
`{2e-4, 1e-4, 5e-5, 2e-5}` in unconstrained test coordinates, with positive
parameters perturbed in log space. A case with no adjacent stable pair is
classified `NONSMOOTH_OR_UNRESOLVED`, not silently omitted. Caustic contact is
reported separately from numerical branch inconsistency.

## 11. Prior boundary owned by E06

M1 integration ultimately requires a proper posterior. The current unbounded
`LogFlat` source-flux prior can make the joint Gaussian posterior improper as
`Fs -> 0`. E01 records that blocker only. E06 must choose and test an explicit
proper synthetic prior for M1 validation and separately record any unresolved
event-specific prior, GAPMOE measure, normalisation, and double-counting
questions. This contract does not invent a production source-flux, CMD,
noise-scale, Galactic, or event-rate prior.

## 12. Definition of contract completion

E03 and E04 satisfy their engine portions only when their native APIs meet the
same-target, failure, diagnostics and call-count tests. E05 satisfies the
adapter portion only when the public-to-native transformations and public
Jacobian order pass for both engines. E08 performs scientific acceptance with
a fixed four-repository lock, including reference log-density/gradient error;
a successful run or finite gradient alone is not acceptance.
