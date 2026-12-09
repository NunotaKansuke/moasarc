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
| LC-to-Galactic physical map/Jacobian | `KeplerGalacticPhysicalAdapter` |
| likelihood/Galactic density | model terms/provider |

The adapter's derived names are never added as independent sampled parameters,
so `g*` and `lom_*` cannot acquire a duplicate scalar prior accidentally.
`CompiledTarget.decode()` and `decode_samples()` expose the derived values to
the downstream geometry and result consumers. `NUTS` uses the same compiled
target and filters retry initial values to sampled names only.

## Kepler chart

The Kepler map follows the MB21333 q-chart algebra. `q1,q2` construct the
instantaneous circular state `(r0,v0_circ,GM)`. The eccentricity vector then
constructs the instantaneous elliptic velocity and the natural gapmoe block:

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

## Nonsingular Galactic Kepler map

The HMC-facing `KeplerGalacticPhysicalAdapter` follows the MB21333 smooth
construction.  Its full square change-of-variables output is

```text
(t0,u0,q,ML,DL,DS,mu_N,mu_E,orbital_radi,e_p,e_q,cos_i,Om_NE,lam)
```

where `(e_p,e_q)` are the Laplace--Runge--Lenz components in the ascending
node basis and `lam` is the instantaneous argument of latitude in that basis.
The classical `(e,omega,nu)` values are not evaluated in the HMC graph: they
would require `A/|A|` and introduce a `1/e` derivative at the circular limit.
They remain a reporting-only convention, with
`e=sqrt(e_p**2+e_q**2)`, `omega=atan2(e_q,e_p)`, and
`nu=lam-omega` away from `e=0`.

The Galactic provider receives only `(ML,DL,DS,mu_N,mu_E)` and evaluates a
density.  MOASARC owns the LC-to-Galactic map and its Jacobian exactly once;
gapmoe is not asked to repeat that transformation.

The photometric Kepler kernel also uses the same reference-state idea.  It
reconstructs `(r0,v0,GM)` and applies elliptic f/g propagation, differentiating
the implicit `delta-E` equation.  It does not construct a unit LRL direction,
so both the photometric value and its autodiff path have a finite circular
limit.

Focused validation includes exact-circular and `e=10^-12...10^-4` probes,
classical/smooth-coordinate equivalence away from zero, the analytic circular
trajectory, and real OB171630/KB230598 legacy-pilot target checks.  The latter
are integration probes, not posterior acceptance runs.

Focused validation is in `tests/test_kepler_orbit_adapter.py`, together with
the existing circular and velocity-chart regression tests. Real-data HMC and
the full suite are not acceptance gates for this migration slice.
