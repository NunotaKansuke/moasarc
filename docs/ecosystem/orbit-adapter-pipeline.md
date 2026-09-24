# Unified orbit-adapter target pipeline

MOASARC now has one explicit route for event-side orbit adapters:

```text
raw sampler coordinates
  -> scalar/raw prior blocks
  -> orbit adapter (derived physical orbit block + its Jacobian)
  -> CompiledTarget values
  -> likelihood / geometry / NUTS
```

The caller selects the route explicitly:

```python
config = moasarc.ParameterizationConfig(
    orbit="circular",                 # or "kepler"
    orbit_adapter=adapter,
    parallax="direct",
)
target = model.compile(parameterization=config)
```

`CircularOrbitPhysicalAdapter` retains the existing
`velocity_stereographic` chart as its raw block and derives `g1,g2,g3`.
`KeplerOrbitPhysicalAdapter` uses the independent canonical raw order
`(DS_raw,q1,q2,a1,a2)` and derives
`(g1,g2,g3,lom_szs,lom_ar)`.  The existing standalone
`velocity_stereographic` and reserved `q` APIs are unchanged.

## Ownership

| Term | Owner |
| --- | --- |
| scalar/raw sampler prior | `BayesModel` parameter prior |
| scalar support/chart Jacobian | `ParameterizationPlan` blocks |
| circular gamma or Kepler natural-five orbit Jacobian | orbit adapter |
| DS raw-to-physical map | adapter configuration; not added a second time |
| `theta_star` relation/scatter | model/`CompiledTarget`; adapter consumes the realized value |
| GAPMOE LC-to-physical map/Jacobian | GAPMOE integration |
| likelihood/Galactic density | model terms/provider |

The adapter's derived names are never added as independent sampled parameters,
so `g*` and `lom_*` cannot acquire a duplicate scalar prior accidentally.
`CompiledTarget.decode()` and `decode_samples()` expose the derived values to
the downstream geometry and result consumers. `NUTS` uses the same compiled
target and filters retry initial values to sampled names only.

## Kepler chart

The Kepler map follows the MB21333 q-chart algebra. `q1,q2` construct the
instantaneous circular state `(r0,v0_circ,GM)`. The eccentricity vector then
constructs the instantaneous elliptic velocity and the natural GAPMOE block:

```text
szs = sinh(x)
ar  = (1 + e1) / (1 - e1**2 - e2**2)
```

`eccentricity_mode` is explicit:

- `thermal`: `e*(cos(omega),sin(omega))` (the historical Gaussian squash);
- `uniform_e`: physical radius `e=1-exp(-|a|²/2)` with natural coordinates
  `sqrt(e)*(cos(omega),sin(omega))`;
- `rayleigh`/`direct`: a smooth bounded Cartesian disk map.

Every mode stays strictly inside `|e| < 1` for finite raw inputs. The exact
zero point is represented by the finite zero vector (the angle is undefined
there), while the physical map and reverse gradients remain finite.
At `a1=a2=0`, the Kepler map agrees with the q circular map and `lom_ar=1`.

The adapter records `lom_reference_epoch`, coordinate order, eccentricity mode,
Jacobian convention, ownership, and package commit. `CompiledTarget` rejects a
configured epoch that disagrees with `MicrolensModel.t_ref`.

Focused validation is in `tests/test_kepler_orbit_adapter.py`, together with
the existing circular and velocity-chart regression tests. Real-data HMC and
the full suite are not acceptance gates for this migration slice.
