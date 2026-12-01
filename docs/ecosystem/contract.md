# M1 technical contract

## Higher-order geometry extension — 2026-09-08

The static M1 ABI below remains compatible. The public batch adapters now
compose MOASARC-owned trajectories/parallax/orbits/xallarap with that native
geometry boundary. See [geometry-bridge.md](geometry-bridge.md) for the current
ownership, parameter, preparation and cache contract. Engines receive geometry
only; physical derivatives are chained in MOASARC. This extension is tested as
an API/derivative connection, not a new global numerical-acceptance campaign.

## Current acceptance scope — user amendment, 2026-09-08

Public wiring implementation: ordinary `Numerics` finite/point settings now
materialize the fixed batch plan per dataset; users need not construct a
low-level M1 curve. Explicit legacy controls select the documented compatibility
route before compilation, never as a response to runtime failure. Conflicting
controls are rejected. Prediction and likelihood share prepared adapters.
Configuration metadata queries perform no magnification solve. In installed
environments without git/readelf, unavailable source/build fields remain
explicitly unavailable (binary SHA is still recorded); absence of research
provenance tools alone is not a runtime numerical failure. Pinned scientific
validation must still establish the required identities independently.

Pipeline smoke acceptance and scientific validation are separate. The completed
seven-physical-parameter smoke (zero production divergences) is sufficient for
the current connection milestone. Longer warmup, R-hat/ESS improvement, dense
accuracy scans and performance optimization are not prerequisites for API work.
Preserve numerical status/error semantics and known limitations; do not claim
scientific acceptance from a short run. The next work is defined in
[the API integration plan](api-integration-plan.md). Historical numerical
criteria below apply when that scientific validation is explicitly resumed,
not as an automatic reason to launch more computations now.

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
parameters below. Uniform sources use autodiff-vbm. By default, fixed linear or
square-root limb darkening uses lcbinint's route; an explicit `engine="vbm"`
uses the LD-capable autodiff-vbm linear-LD route when `d=0`.

The public Bayesian boundary nevertheless requires an explicit
`microlensing=MicrolensModel(...)` on every `BayesModel`. Higher-order switches
are validated and retained in that object so the requested physical
configuration is visible. This historical static M1 scope is extended by the
MOASARC-owned geometry bridge above; the public batch route now supports those
effects. Legacy execution still rejects them rather than dropping them.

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

The LD-capable autodiff-vbm route consumes fixed linear `c` with `d=0`; its
additional native `a1` derivative lane is contracted away because the source
profile is dataset-fixed at the MOASARC boundary. LCBININT consumes fixed
`c,d` and remains the route for two-coefficient profiles. An implementation
may use attributes for static plan fields, but their values remain part of the
plan identity. Buffer order, dtype, shape, and semantic outputs cannot be
changed without a target-version bump.

MOASARC also accepts the newer autodiff-vbm public trajectory API
(`binary_mag_from_trajectory` and `binary_mag_gradient_report`) when the
legacy internal M1 symbols are absent. This is a backend compatibility route;
the public MOASARC geometry order and fixed-mask/JVP contract are unchanged.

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

2026-09-08 user amendment: distinguish an unavailable computation from an
available approximation that exceeds its requested numerical budget. Invalid
input and structural/root failures still fail closed; never invent A/J values.
For budget exceedance, normal mode is now non-strict:

- strict: a value-budget failure masks both A and J. For a gradient-budget
  failure, a finite value may be retained for diagnostics, but an uncertified
  Jacobian row is NaN and status is `GRAD_UNCERTIFIED` or a more specific
  failure;
- non-strict: computed finite A/J estimates are returned with the same
  `VALUE_UNCERTIFIED` or `GRAD_UNCERTIFIED` status and retained value/gradient
  error estimates; they must never be relabelled certified.
  If no finite row exists, it is NaN.

If a finer refinement pass fails after a complete earlier estimate exists,
retain that earlier complete estimate and its error diagnostics. Never replace
it with partial flux, or discard it merely because further certification failed.
Finish all remaining integration cells before returning. This remains
uncertified even if the earlier K/G discrepancy is small. Retaining an earlier
iterate of the same method is not a cross-engine or point-source fallback.

`EvaluationPlan.strict=False` is the user-selected normal default. Scientific
acceptance still depends on failure rate, independent reference density/gradient
error and sampler diagnostics. Strictness remains materialised in the plan;
returning a useful estimate is not a certificate or production acceptance.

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
zero. Diagnostics are silent by default. `warn_on_uncertified=True` enables
host warning summaries, including at runtime under JIT/JVP, without changing
the numerical identity. The default has no reporting callback; opt-in reporting
uses at most one callback per full curve, never a scalar epoch FFI loop.
Existing engine names alone (`"vbm"`, `"lcbinint"`)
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

## 11. Prior and Galactic-provider contract (E06)

### 11.1 Measures and ownership

Every factor must declare the measure with respect to which its density is
defined. MOASARC owns only the map from its sampler coordinates `z` to the
sampled physical variables `theta` and adds
`log |d theta / d z|` once. A one-dimensional prior supplied through
`model.prior(name, prior)` is a density in the named physical variable. A
GAPMOE provider owns its transformation from the ordered light-curve variables
to `(ML, DL, DS, mu_N, mu_E)` and adds that physical-model Jacobian once.
Neither side may reproduce the other's Jacobian.

For a source flux represented internally by `y=log(Fs)`, for example,

```text
log target(y) = log p_phys(Fs=exp(y)) + y + all non-prior factors.
```

The `+y` is the MOASARC sampler-chart Jacobian. It is not part of a GAPMOE
event-rate or CMD factor. The current source-flux ratio chart has determinant
`product_b Fs_b`; the same rule applies jointly and the determinant is added
once, independent of which dataset is the reference. The default
`flux_parameterization="baseline_source"` chart uses `Fbase=Fs+Fb` as the
baseline coordinate and decodes `Fb=Fbase-Fs`; its `(Fs,Fbase)` to `(Fs,Fb)`
map has unit determinant, so no additional physical Jacobian is introduced.
The explicit `flux_parameterization="independent"` value is retained only for
compatibility with old targets.

GAPMOE's public meanings are distinct:

- `log_density(..., magnitudes=...)` is the event density conditional on the
  supplied CMD location, `log p(event | CMD)`. It excludes the marginal CMD
  density and is only a factor as a function of flux. A separate proper source
  flux prior is required and no flux-to-magnitude Jacobian is added here.
- `log_joint_density(..., magnitudes=...)` includes the source CMD density,
  `log p(event, CMD)`. When it is used as a density over sampled physical
  source fluxes, the adapter must add the physical calibration Jacobian. For
  `m_b = ZP_b - 2.5 log10(Fs_b/F_unit,b)`, this is
  `sum_b[log(2.5/log(10)) - log(Fs_b)]`, followed by the unit-determinant map
  from the two independent named magnitudes to
  `(reference_magnitude, blue-red)`. No independent CMD/Fs prior may then be
  added for those two degrees of freedom.

The M1 joint-CMD route requires exactly two independent calibrated source
magnitudes and requires the reference band to equal either the blue or red
colour band. If all three names are distinct, the CMD chart has only two
coordinates and its map from three fluxes is not invertible; the remaining
flux degree of freedom needs an explicit proper conditional model and is not
supported by this M1 adapter. Additional datasets in the same band likewise
need an explicit cross-calibration/colour relation or their own proper Fs
prior. Dataset labels must never be assumed to be photometric band names.

The provider is the sole owner of its `include_event_rate` choice. Its metadata
must state whether the factor is present; MOASARC and user factors must not add
it again. The same exclusivity applies to source information:

- the **conditional route** uses GAPMOE `log_density`, an explicit proper Fs
  prior, and at most one externally calibrated surface-brightness relation;
- the **joint-CMD route** uses GAPMOE `log_joint_density` plus the calibration
  Jacobian. If `theta_star_mas` is included through GAPMOE's CMD radius moments,
  MOASARC must not also add its `StellarModel.surface_brightness` conditional.

A hybrid that multiplies a GAPMOE CMD-derived theta-star density by the current
surface-brightness relation is rejected until an explicit latent-star
generative model shows that the two terms are conditionally independent.
GAPMOE currently returns its theta-star conditional as a density with respect
to `d log(theta_star)`. The adapter must declare that measure and either
convert it to physical `d theta_star` by subtracting `log(theta_star)`, or use
the existing internal `LogFlat` support measure to cancel MOASARC's positive
log-chart Jacobian. It must do exactly one of these; the provider term plus the
sampler chart must reduce to the normalized density in `log(theta_star)`.

### 11.2 Proper synthetic photometric prior

M1 validation uses normalized synthetic flux units, with the generated source
flux `F0_b=1` in each band. It is a test model, not a production event default:

```text
log(Fs_b/F0_b) ~ Normal(0, 1)       with density relative to dFs_b
Fb_b/F0_b      ~ Normal(0, 5)
log_k_b        = 0                  (fixed; quoted data errors are used)
```

Thus the physical Fs prior is log-normal and includes `-log(Fs_b)`. In log-Fs
sampler coordinates this cancels only the chart Jacobian, leaving a normalized
Normal density. The target must tend to `-infinity` as `Fs -> 0`; it must not
approach a constant plateau. Negative blend flux remains allowed but proper.
All seven light-curve parameters also require explicit proper priors in the E08
synthetic model; the engine fixture values are not implicit prior centres.

For the proposed `LogNormal(scale, sigma_log)`, with
`z=log(value/scale)/sigma_log`, the exact physical density is

```text
log p(value) = -0.5*z^2 - log(sigma_log*sqrt(2*pi)) - log(value), value > 0.
```

`scale` and `sigma_log` must be finite and positive, and invalid support returns
`-infinity` without a NaN intermediate or gradient.

MOASARC must provide a normalized log-normal physical prior (or an exactly
equivalent custom prior), and joint Gaussian assembly must not silently fill a
missing `Fs`, `Fb`, or noise-scale prior with `LogFlat` or `Flat`. A user must
declare each parameter or fix it. Event-specific calibrated magnitude priors,
blend priors, outlier/noise models, extinction, and zero points remain
unresolved user inputs; E06 intentionally defines no production defaults.

The deterministic E06 fixture records the current counterexample. With its
three-point Gaussian likelihood and `Fb=2`, the current `LogFlat` target in
log-Fs coordinates is `-3.2568155955` at `log Fs=-20` and
`-3.2568155996` at `-100`, with gradients tending to zero. Under the M1
log-normal prior the corresponding values are `-204.1757541287` and
`-5004.1757541328`, and the gradients point back toward finite flux. The
post-change test must also verify normalization in physical Fs and equality of
the physical-prior-plus-chart result to a standard Normal density in log Fs.

### 11.3 Provider names, context, and units

A MOASARC-facing provider exposes an immutable ordered `names` tuple and a pure
JAX `log_density(values)` method. `names` contains every sampled or fixed model
value read by the provider, including dynamic `theta_star` and source-flux
labels. Packing into GAPMOE's `theta` is strictly
`[values[name] for name in param_type.names]`; it must never reuse the E01
seven-vector positionally. Duplicate, missing, or extra semantic aliases fail
at compile time. Static event configuration is immutable provider metadata,
while dynamic context is constructed from declared names.

The required unit contract is:

| quantity | unit / convention |
| --- | --- |
| `t0`, `tE` | MOASARC event time coordinate and days |
| `u0`, `rho`, `piEN`, `piEE`, `q`, `s` | dimensionless |
| `alpha` | radians, E01 trajectory convention |
| `DL`, `DS` | kpc |
| `theta_star` / GAPMOE `thS`, `thetaE` | mas |
| `ML` | solar masses |
| `mu_N`, `mu_E`, `mu` | mas/yr, GAPMOE sky convention |
| `vEarth` | `(N,E)` in AU/yr at the declared reference epoch |
| `Fs_*`, `Fb_*` | the matching `LightCurveData` flux unit |
| magnitudes | named apparent magnitudes with explicit zero point, flux unit, extinction convention, and band map |

For M1 static/no-parallax source-conditioned histograms, GAPMOE currently
requires sampled distance (`distance="sample"`): its ordered core names are
`(t0,tE,u0,rho,DL,DS)` and dynamic context requires `thS=theta_star` in mas.
The source-flux names needed for magnitude calibration and `theta_star` are
additional provider requirements. Unconditioned distance-marginalized use has
core names `(t0,tE,u0,rho)`. Parallax routes additionally require
`(piEN,piEE)` and immutable `vEarth`; these are outside M1.

GAPMOE does not currently supply priors for M1 `alpha`, `s`, `q`, `Fs_*`,
`Fb_*`, or `log_k_*`. For the raw-error absolute-ratio route, the equivalent
explicit noise names are `error_scale_*` and `error_floor_ratio_*`; they are
still MOASARC sampler parameters with caller-owned priors. MOASARC must
declare them separately unless an explicit future provider capability says it
owns one. Sampled limb-darkening
coefficients, parallax, lens orbital motion, xallarap, binary sources, triple
lenses, GP/student-t noise, and source-selection uncertainty are unsupported by
the M1 target. Fixed `c,d` are engine configuration, not inferred variables.

### 11.4 Differentiable histogram acceptance

The pinned GAPMOE `2bc90df` nearest-pair murel lookup is not acceptable when
`DL` or `DS` is sampled. The deterministic fixture gives, at `DL=.25 kpc` and
`mu=5 mas/yr`, `p_mu=.0112` just below `DS=1 kpc` and `.0097` just above it,
while both reverse-mode distance gradients are zero. A provider must reject
this capability combination at compile time until a smooth path is selected.
Nearest lookup remains permissible when all affected distances are fixed or
integrated out and no sampled coordinate crosses the pair boundary.

The first accepted smooth implementation is a convex, available-corner
interpolation of the normalized conditional murel marginals, extended to
source-group histograms. Invalid triangular-grid corners receive zero weight
and the remaining non-negative corner weights are renormalized. Source-group
weights are also a normalized non-negative mixture. Interpolating raw log
densities without explicit renormalization is not accepted. The existing
product-of-marginals semantics is retained for M1; changing the mu/phi
dependence is a separate prior change.

Acceptance uses the raw histogram tables, not two wrappers around the same new
kernel:

1. all evaluated murel densities are non-negative (allowing only roundoff down
   to `-1e-14`) and all interior value/forward/reverse gradients are finite;
2. independent quadrature gives `abs(integral-1) <= 5e-3` separately for mu
   and phi at every available pair centre, cell midpoint, each source-group
   basis vector with non-zero mass, and fixed mixed weights; a zero-mass group
   remains identically zero and is reported rather than divided by zero;
3. at every original pair centre the smooth evaluator matches the pinned
   nearest evaluator on the fixture evaluation grid with
   `rtol=3e-6, atol=1e-12`;
4. across every interior distance-cell boundary, probes displaced by
   `1e-8` times the local grid spacing differ by at most
   `1e-6*max(1,abs(p_left),abs(p_right))`;
5. the distance-prior-weighted total-variation change from the pinned nearest
   distribution, reported separately for mu and phi and for every source
   group, is at most `0.05` on average and `0.15` at the 95th percentile.
   These are M1 change-budget thresholds, not claims that nearest interpolation
   is physical truth. Exceeding either threshold requires a new scientific
   decision rather than loosening it;
6. after integrating over mu and phi, the `(ML,DL,DS)` marginal changes by no
   more than the `5e-3` quadrature budget. E08 must separately report the
   posterior sensitivity of physical summaries.

CMD bilinear interpolation must make denominators safe before division. For an
out-of-range component, intermediate arithmetic, value/JVP, and reverse AD
must remain finite; the public density is exactly zero with zero derivative.
Log-density callers must take `log` only after replacing invalid zero operands
by a finite safe value, then return `-infinity` for invalid support. The fixture
counterexample `reference=-.1,color=.5` must change from `(0, NaN)` to
`(0, 0)` without changing the in-range values/gradients at `reference=0,.1`.

## 12. Definition of contract completion

### Root-isolation arithmetic follow-up — 2026-09-08

For the opt-in critical-event policy, successful original root locators and
identity carriers must remain unchanged. An isolation certificate-uncertainty
failure may trigger one bounded fresh retry using exact-Dyadic coefficients
of the same frozen polynomial: exact translation before outward interval
evaluation, and exact point signs when rounded coefficient intervals are
indecisive. Clear partial root lists and count work from both passes. Do not
relax simple-root, separation, positive-radius, lift, IFT or topology gates.
This numerical retry is not a different-engine fallback or sampler retry.
True degeneracies remain invalid. Reporting remains best-effort for complete
computed estimates, warnings opt-in, with strict masking explicitly requested.

NUTS diagnostics must distinguish warmup from production and inspect actual
leapfrog proposals, not infer all-proposal correctness from retained draws.
The E08 trace records position, momentum, potential gradient, signed step,
mass, trajectory-initial energy and energy error; saved production step counts
and divergence flags are reconciled against the trace.

### Completion gate

E03 and E04 satisfy their engine portions only when their native APIs meet the
same-target, failure, diagnostics and call-count tests. E05 satisfies the
adapter portion only when the public-to-native transformations and public
Jacobian order pass for both engines. E08 performs scientific acceptance with
a fixed four-repository lock, including reference log-density/gradient error;
a successful run or finite gradient alone is not acceptance.
