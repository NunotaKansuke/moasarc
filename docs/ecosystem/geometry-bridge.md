# MOASARC-owned geometry bridge — 2026-09-08

## Ownership and execution

MOASARC owns the event-to-geometry equations and their derivatives. The native
engines do not receive time, sky coordinates, orbital elements or a Bayesian
model on the batch route. The existing public entry points remain unchanged:

```python
physics = moasarc.MicrolensModel(
    parallax=True, terrestrial=True, orbital_motion="circular",
    xallarap="circular_elements", t_ref=9500.,
)
model = moasarc.BayesModel(event=event, microlensing=physics, engine="lcbinint")
# Use engine="vbm" to construct the same physical model with the other engine.
prediction = model.predict(values)
```

`event` supplies `SkyCoord`, fixed observation times and dataset `Site`/LD.
The runnable [API example](../../examples/api_pipeline.py) includes the data,
effect coefficients and a compiled likelihood example. No native import,
cache handle or manual coordinate conversion is required by the user.
Choose the engine before preparation; use a new model to change configuration.

```text
Event/Site + MicrolensModel → prepared observer projections (once)
physical parameter vector → JIT geometry → native whole-curve magnification
physical gradient         ← JAX chain rule ← native geometry Jacobian
```

The internal canonical boundary is `(x, y, rho, q, separation)` in VBM COM
coordinates; `x`, `y`, `separation` are epoch arrays and `rho`, `q` are scalars.
The engine adapter owns the LCBININT sign changes and reciprocal mass ratio,
including their derivatives. Fixed LD, finite/point mask, numerical policy and
error budgets are separate execution controls. The native Jacobian has only
five geometry columns. Physical parameters never become native-engine ABI
arguments; new trajectory physics need not change either integrator.

`PreparedGeometry` and `_BatchCurve` are internal, not extra public APIs.
The advanced `NativeM1Batch`/`compile_m1_curve` static-M1 interface remains
compatible. Legacy execution remains static-only and rejects higher effects.
The batch route supports binary lenses with a single source. Other lens/source
configurations are explicitly unsupported, not silently replaced.

## Parameters and conventions

All active coefficients must be supplied as scalar physical values, through
`predict(values)` or explicit `prior`/`fixed` declarations for inference.
Missing coefficients are errors; effect switches do not invent their priors.

| Effect | Additional parameter names |
| --- | --- |
| Annual/observer parallax | `piEN`, `piEE` |
| Circular lens orbit | `g1`, `g2`, `g3` |
| Kepler lens orbit | `g1`, `g2`, `g3`, `lom_szs`, `lom_ar` |
| `circular_elements` xallarap | `xi_1`, `xi_2`, `period_xa`, `inc_xa`, `peri_xa` |
| `orbital_elements` xallarap | same plus `ecc_xa` |
| `circular_velocity` xallarap | `xi_1`, `xi_2`, `w1`, `w2`, `w3` |
| `kepler_velocity` xallarap | same plus `xa_szs`, `xa_ar` |

Base names stay `t0,tE,u0,alpha,s,q,rho`. Time/period units are days, angles
are radians, orbit rates are day⁻¹, and projected lengths use Einstein-radius
units. `inc_xa` is inclination; `peri_xa` is mean anomaly at `t_ref` in this
parameterization, not an additional argument of periapsis. `xi_1,xi_2` set the
projected xallarap amplitude/orientation. Velocity modes preserve the native
three-dimensional reference-state convention. Kepler `*_szs` is the ratio of
line-of-sight to projected separation and `*_ar` is the native semimajor-axis
ratio (> 0.5, also requiring a valid bound, nondegenerate orbit). Element mode
requires `period_xa > 0` and `0 <= ecc_xa < 1`. True invalid geometry remains
invalid; this is distinct from a finite but uncertified magnification result.

Circular zero-rate limits have finite AD. The Kepler solver uses safeguarded
Newton steps and an implicit JVP, avoiding differentiation through iteration
history. A representative high-eccentricity residual test includes `e=.999999`;
it is not acceptance of every degenerate three-dimensional orbital chart.

Parallax uses a fixed `t_ref` and fixed observation times, not sampled ephemeris
or sky parameters. Annual, ground-site and spacecraft projection coefficients
are prepared once; neither table interpolation nor astronomy libraries run
inside posterior evaluation. Changing `piEN/piEE` only combines two prepared
arrays. Differentiating observation times on this prepared route is explicitly
rejected, rather than returning a partial time derivative. To predict at new
times, prepare new data/model. Observation/table arrays are immutable after
preparation; sky/site/configuration replacement is guarded by the model.

One spacecraft ephemeris shared by all datasets selects its position and
velocity at `t_ref` as the trajectory reference. The same affine tangent
is removed from every dataset. A piecewise-linear satellite ephemeris uses
the slope of the containing Cartesian segment (right-hand segment at an
interior knot). Mixed-observer events default to Earth and accept a common
spacecraft reference through `MicrolensModel.reference_observer`. Set this
option to `"earth"` to reproduce historical spacecraft fits. Physical
parameters and their declared priors use the chosen reference.

Legacy importers must convert reference epochs before calling the fixed-
`t_ref` target. `moasarc.rebase_parallax_reference()` converts
`(t0,tE,u0,alpha,piEN,piEE)` from one parallax linearization epoch to another;
`moasarc.rebase_kepler_reference()` performs the corresponding conversion of
`(s,alpha,g1,g2,g3,lom_szs,lom_ar)`. When both effects are present, apply the
Kepler rebase first and subtract the parallax result's `frame_rotation` from
the rebased orbit angle. This is a coordinate conversion at the integration
boundary, not a posterior term or an additional Jacobian in the target.

The bundled Horizons table covers 2000–2050 (actual row coverage is checked,
with light-time correction margin). It preserves the existing HJD-like,
JD-minus-2450000 convention and linear interpolation of Cartesian positions
and velocities; it is not a newly introduced BJD/TDB conversion service.
`Site('space', table)` takes full JD, RA degrees, Dec degrees and distance AU,
with Cartesian linear interpolation matching the existing native convention.
The spacecraft correction replaces the ground-site correction, not the annual
term. Out-of-table observations fail at preparation instead of extrapolating.

## Caches, lifetime and numerical semantics

MOASARC keeps resolved adapters/JIT targets for prediction and likelihood.
Annual projections are shared through a bounded preparation cache; distinct
observer datasets retain their own prepared geometry. Under a compiled target,
geometry, its chain rule and the native invocation form one JAX executable.
There is no Python per-epoch dispatch. An ordinary value/JVP uses one native
Jacobian call and no separate forward solve; diagnostic prediction uses one
forward call. Configuration inspection performs no solve.

LCBININT owns a bounded worker-local workspace behind its existing batch FFI:

- One retained magnifier per worker preserves its existing lens-keyed caches.
  A change of fixed LD rebuilds that magnifier. No mutable instance is shared
  between concurrent workers; caller/proposal ordering is not assumed.
- At most 1,024 exact geometry/value/Jacobian entries per worker. Keys include
  all five inputs, both LD coefficients, three tolerances and refinement policy.
  Full capacity clears the entries before insertion; curves larger than this
  capacity may get no repeat benefit. No approximate parameter matching occurs.
- Forward and Jacobian evaluations can reuse the same authoritative result.
  Failed solves are not retained. Finite uncertified estimates retain their
  status and errors; strict/warning presentation is applied after lookup.
- Internal `_jax_ir.geometry_cache_info()` and
  `_jax_ir.reset_geometry_cache(enabled=True)` support tests and diagnostics.
  Reset is lazy per worker at its next batch, not cancellation of in-flight
  work. Synchronize before resetting counters for an exact measurement.
- Result diagnostic arrays describe the originating solve, including on a
  hit. They are not a count of newly executed work. Live hit/miss counters are
  separate. No fabricated work count replaces unavailable native diagnostics.

The current critical-event driver bypasses the historical caustic/router
workspace. Its measured repeat improvement is **exact-result reuse**, not
continuation seeds. Changing physical parameters generally misses that cache.
Future engine-specific warm starts can live behind this same boundary, but
cross-proposal critical-event seed reuse is not implemented or claimed here.
VBM uses its existing geometry FFI; no new persistent VBM cache is claimed.

Warnings remain off by default. `warn_on_uncertified=True` enables them;
`strict=True` is opt-in. Cache hits must not turn uncertified values into
certified ones, conceal a failure, or change the target with execution history.

## Evidence and remaining scope

`tests/test_geometry_bridge.py` checks independently implemented native orbit,
annual/terrestrial/space geometry, parameter gradients at two finite-difference
steps through both engines, zero-rate/high-eccentricity cases, invalid inputs,
configuration drift and one-native-call AD. `tests/test_geometry_cache.py`
checks cached/uncached equality, changed-key invalidation and worker/reset
behavior. Existing static tests are retained, including historical fixtures.

`scripts/benchmark_geometry_bridge.py` separates preparation/compilation,
packed-vector steady-state geometry, exact repeats and changed inputs with
cache enabled/disabled. It synchronizes CPU float64 evaluation with one native
thread and records inputs, plans and source/binary hashes. See the saved
`artifacts/geometry-bridge-20260908/` report for measured results. The small
three-epoch workload is not a throughput, HMC speedup or global-accuracy claim.
No new long HMC or integrator-accuracy campaign is required for this connection.

Remaining extensions are other lens/source multiplicities, GP/Student-t terms,
and engine-specific continuation/multiband-moment reuse. Those do not require
moving physical geometry back into the magnification engines.

## Source provenance

Orbital primitives were adapted into MOASARC from
`lcbinint/python/lcbinint_jax/higher_order.py` at `08c9e39`; all runtime ownership
and subsequent fixes are local to MOASARC. Native comparisons use the isolated
integration checkout, not the concurrently edited original working tree.
The Earth table is copied unchanged from LCBININT's
`data/earth_orbital_parallax_table.txt` and packaged with MOASARC. Its original
Horizons/DE441/ICRF header is retained; SHA-256 is
`15215b372b6e4ebdedb99832080c7fff4e21f8125624da9318ae13e2057e5db0`.
No magnification-engine installation is needed to construct geometry itself.
