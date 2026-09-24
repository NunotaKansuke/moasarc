# Velocity-stereographic orbit chart

This document records the first MOASARC migration of the MB21333 HMC orbit
chart. It is an independent chart family; it does not replace `linear` or the
reserved `q` chart, and it does not add the Kepler eccentricity-vector
coordinates.

## Coordinates and ownership

The public chart name is `velocity_stereographic`. Its canonical sampler
order is

```text
(DS_raw, z_v1, z_v2)
```

The chart maps to the historical manual/linear orbit block

```text
(DS_raw, gamma1_over_gamma3, gamma2_over_gamma3)
```

`z_v1,z_v2` are unconstrained sampler coordinates. With configured positive
scales `s1,s2`, the reusable map is

```text
v = (s1*z_v1, s2*z_v2)
r = ||v||
d = tanh(r) * v/r
n = (2*d1/(1+||d||²), 2*d2/(1+||d||²),
     (1-||d||²)/(1+||d||²))
```

where the radial factor is evaluated with a zero-safe series at the origin.
Consequently `||n||=1` and the default branch has `n3 > 0`. The old ratio
coordinates are `n1/n3,n2/n3`, followed by the optional historical affine
centre and scale. `gamma` is a derived direction; a physical speed can be
applied explicitly with `chart.gamma_from_direction(...)`.

The chart owns only this coordinate boundary. The reusable
`CircularOrbitPhysicalAdapter` in `moasarc.orbit_physics` is the explicit next
boundary for a circular orbit: it accepts a realized `theta_star`, parallax,
and event-side raw-DS calibration, then returns physical `(g1,g2,g3)` and the
ordered GAPMOE circular interface vector. It does not derive `theta_star`
from fluxes, import a likelihood, or duplicate GAPMOE's LC-to-physical
Jacobian. A Kepler orbit still has its own separate `lom_szs,lom_ar` path.

## API

```python
import math
import moasarc

chart = moasarc.VelocityStereographicOrbitChart(
    ds_bounds=(0.1, 15.9),
    velocity_scales=(0.27700382, 0.50379525),
    old_ratio_center=(0.2, 1.0),
    old_ratio_scales=(0.3, 0.3),
    gamma3_branch="positive",
    lom_reference_epoch=9488.0,
)

old = chart.forward(new)          # old <- new
new = chart.inverse(old)          # new <- old
log_j = chart.log_abs_det_jacobian(new)
new_target = chart.compose_target(old_target)

adapter = moasarc.CircularOrbitPhysicalAdapter(
    chart,
    config=moasarc.CircularOrbitAdapterConfig(
        ds_config=moasarc.DSRawConfig("logit", 0.1, 15.9),
        # MB21333's old context used DS_raw = centre + 0.3*z.
        ds_raw_center=math.log((9.8 - 0.1) / (15.9 - 9.8)),
        ds_raw_scale=0.3,
    ),
)
state = adapter.decode_new(new, theta, theta_star, piEN, piEE)
gamma = state.gamma
gapmoe_lc = state.gapmoe_coordinates
# GAPMOE remains the owner of its physical map and its Jacobian:
physical = adapter.map_to_physical(state, param_type, {"thS": theta_star, "vEarth": vEarth})
# Optional old-HMC complement (lens/parallax scales are event context):
log_hmc_j = adapter.hmc_to_circular_log_abs_det_jacobian(
    chart.forward(new), theta, theta_star, piEN, piEE,
    lens_coordinate_scales, pi_scales,
)
```

The adapter's default `theta` order is
`(t0, log_tE, u0, log_q, log_s, rho_raw, alpha)`; `theta_star` is the realized
source radius in mas, and `(piEN, piEE)` are the physical parallax components.
The default GAPMOE interface order is
`(t0,tE,u0,rho,q,s,alpha,piEN,piEE,g1,g2,g3)`.

`ParameterizationConfig(orbit="velocity_stereographic", orbit_chart=chart)`
exposes the same block through `build_parameterization` when the model's
declared orbit names are the old manual names. For a target whose physical
adapter produces those names separately, use `chart.compose_target` at the
old-coordinate boundary or `adapter.compose_new_target` when the physical
target consumes the complete decoded state. The latter adds the gamma-wrt-old
and chart old-wrt-new terms once; GAPMOE still owns its own physical Jacobian.

The explicit values above reproduce the historical MB21333 ratio convention
and DS interval. A generic chart may retain the constructor defaults, but a
reproduction analysis must record all of these values in metadata. The
adapter's `ds_raw_center`/`ds_raw_scale` are optional event-context values;
the identity defaults are appropriate when `DS_raw` itself is the sampler
coordinate.

`coordinate_order` and `old_coordinate_order` may be explicit permutations of
the canonical orders. `DSRawConfig` supports `identity`, `log`, and bounded
`logit` distance maps. The DS map is available through `ds_from_raw`,
`raw_from_ds`, and `log_abs_det_ds_d_raw`; it is intentionally not included in
the old/new orbit-chart Jacobian because `DS_raw` is carried unchanged on both
sides. If a caller changes the DS coordinate itself, that separate physical
Jacobian must be added exactly once by the caller.

## Jacobian convention

The target hook implements

```text
logp_new(new) = logp_old(chart.forward(new))
                + log|det d(old_coordinates)/d(new_coordinates)|
```

The determinant is computed with JAX `jacfwd` and `slogdet`, including the
configured velocity scales and old ratio affine scales. A singular or
non-finite point returns `-inf` rather than a NaN contribution. The metadata
explicitly records:

- chart and both coordinate orders;
- velocity and old-ratio scales;
- DS transform/bounds and whether its Jacobian is included;
- LOM reference epoch;
- gamma3 branch and `n3` convention;
- package/version/commit provenance.

The physical adapter metadata additionally records the DS raw affine
calibration, theta coordinate order, GAPMOE interface order, and the fact that
theta-star scatter is caller/model-owned rather than deterministic.
`hmc_to_circular_log_abs_det_jacobian` is the complementary old-HMC lens,
parallax, and gamma term; it deliberately does not include theta-star scatter
or GAPMOE's physical Jacobian.

## Reference correspondence

The implementation follows
`run_gamma3_velocity_chart_hmc.py` and
`diagnose_gamma3_velocity_chart.py`:

1. `inverse_stereographic_velocity` is the scaled `tanh(||v||)` disk map.
2. `velocity_to_stereographic` is the positive/negative branch inverse.
3. The old block keeps `DS_raw`, converts the direction to `n1/n3,n2/n3`,
   and applies the historical centre/scale.
4. `CircularOrbitPhysicalAdapter` reverses that affine ratio convention,
   applies the MB21333 circular rate algebra, and packs
   `(t0,tE,u0,rho,q,s,alpha,piEN,piEE,g1,g2,g3)`.
5. The chart and gamma-map targets add their respective JAX autodiff
   `slogdet` terms once; the GAPMOE physical Jacobian remains external.

The MOASARC implementation additionally makes the radial origin differentiable
and exposes configuration/metadata instead of hard-coding MB21333 values.

## Verification and scope

`tests/test_velocity_stereographic.py` covers round trips, unit-sphere and
branch invariants, finite origin gradients, finite-difference/JAX Jacobian
agreement, scale dependence, target equivalence, DS-Jacobian separation,
coordinate permutations, the parameterization hook, and metadata provenance.
`tests/test_circular_orbit_adapter.py` compares the physical adapter against an
independent transcription of the old MB21333 algebra, including DS and
theta-star handling, gamma Jacobians, GAPMOE interface packing, target
composition, and (when GAPMOE is installed) physical outputs.
Existing `linear`, `q` reservation, physical geometry, and engine tests remain
separate regression gates. A future Kepler/eccentricity-vector chart should
reuse this boundary and add its own constrained element map and physical
Jacobian; it must not silently change this chart's three-coordinate contract.
