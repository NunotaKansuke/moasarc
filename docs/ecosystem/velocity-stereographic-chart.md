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

The chart deliberately stops at this coordinate boundary. MOASARC's physical
geometry bridge and GAPMOE may use physical `g1,g2,g3` (and, for a Kepler
orbit, `lom_szs,lom_ar`), but those values are not the latent `z_v1,z_v2`. An
event-specific speed/DS relation and the physical HMC-to-geometry Jacobian
remain caller-owned. This avoids importing the MB21333 likelihood or
duplicating a GAPMOE Jacobian.

## API

```python
import moasarc

chart = moasarc.VelocityStereographicOrbitChart(
    ds_bounds=(1.0, 10.0),
    velocity_scales=(0.27700382, 0.50379525),
    old_ratio_center=(0.0, 0.0),
    old_ratio_scales=(1.0, 1.0),
    gamma3_branch="positive",
    lom_reference_epoch=9488.0,
)

old = chart.forward(new)          # old <- new
new = chart.inverse(old)          # new <- old
log_j = chart.log_abs_det_jacobian(new)
new_target = chart.compose_target(old_target)
```

`ParameterizationConfig(orbit="velocity_stereographic", orbit_chart=chart)`
exposes the same block through `build_parameterization` when the model's
declared orbit names are the old manual names. For a target whose physical
adapter produces those names separately, use `chart.compose_target` at the
target boundary instead of pretending that GAPMOE's physical names are HMC
latent names.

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

## Reference correspondence

The implementation follows
`run_gamma3_velocity_chart_hmc.py` and
`diagnose_gamma3_velocity_chart.py`:

1. `inverse_stereographic_velocity` is the scaled `tanh(||v||)` disk map.
2. `velocity_to_stereographic` is the positive/negative branch inverse.
3. The old block keeps `DS_raw`, converts the direction to `n1/n3,n2/n3`,
   and applies the historical centre/scale.
4. The target adds the JAX autodiff old-wrt-new `slogdet` once.

The MOASARC implementation additionally makes the radial origin differentiable
and exposes configuration/metadata instead of hard-coding MB21333 values.

## Verification and scope

`tests/test_velocity_stereographic.py` covers round trips, unit-sphere and
branch invariants, finite origin gradients, finite-difference/JAX Jacobian
agreement, scale dependence, target equivalence, DS-Jacobian separation,
coordinate permutations, the parameterization hook, and metadata provenance.
Existing `linear`, `q` reservation, physical geometry, and engine tests remain
separate regression gates. A future Kepler/eccentricity-vector chart should
reuse this boundary and add its own constrained element map and physical
Jacobian; it must not silently change this chart's three-coordinate contract.
