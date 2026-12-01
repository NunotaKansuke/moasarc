"""Backend-neutral differentiable magnification engines."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import subprocess
import sys

from .physics import LimbDarkening, MicrolensModel, Numerics


_ENGINE_NAMES = {"auto", "vbm", "lcbinint"}


@dataclass(frozen=True)
class Engine:
    """Select a magnification implementation without exposing its API.

    ``auto`` chooses ``vbm`` for a uniform source and ``lcbinint`` when a
    dataset has non-zero limb darkening.  The choice is made once when a
    likelihood is built and therefore cannot change inside an HMC trajectory.
    """

    name: str = "auto"

    def __post_init__(self):
        name = str(self.name).lower().replace("autodiff-vbm", "vbm")
        if name not in _ENGINE_NAMES:
            raise ValueError("engine must be 'auto', 'vbm', or 'lcbinint'")
        object.__setattr__(self, "name", name)

    def resolve(self, limb_darkening=None):
        limb_darkening = limb_darkening or LimbDarkening.none()
        if not isinstance(limb_darkening, LimbDarkening):
            raise TypeError("limb_darkening must be moasarc.LimbDarkening")
        has_profile = limb_darkening.c != 0.0 or limb_darkening.d != 0.0
        selected = "lcbinint" if self.name == "auto" and has_profile else self.name
        selected = "vbm" if selected == "auto" else selected
        if selected == "vbm" and has_profile:
            raise ValueError(
                "the vbm engine supports only a uniform source; choose "
                "engine='lcbinint' or engine='auto' for limb darkening"
            )
        return selected

    def curve(self, *, limb_darkening=None, microlensing=None, numerics=None, sky=None):
        limb_darkening = limb_darkening or LimbDarkening.none()
        microlensing = microlensing or MicrolensModel()
        numerics = numerics or Numerics()
        selected = self.resolve(limb_darkening)
        if selected == "vbm":
            return _VbmCurve(microlensing, numerics, sky=sky)
        return _LcbinintCurve(microlensing, numerics, limb_darkening)

    def magnification(
        self,
        times,
        values,
        *,
        limb_darkening=None,
        microlensing=None,
        numerics=None,
        sky=None,
    ):
        return self.curve(
            limb_darkening=limb_darkening,
            microlensing=microlensing,
            numerics=numerics,
            sky=sky,
        ).magnification(times, values)


def _repository_root():
    """Locate the checkout root, resolving to the main repo from a worktree.

    ``Path(__file__).resolve().parents[2]`` assumes ``<repo>/python/moasarc/
    engines.py``; that breaks when this file additionally lives under
    ``.claude/worktrees/<name>/``, since it never walks past the worktree
    directory. ``git rev-parse --git-common-dir`` always points at the main
    checkout's ``.git``, in a normal checkout and in any of its worktrees, so
    prefer that and only fall back to the fixed-depth heuristic when git is
    unavailable (e.g. an installed sdist with no ``.git`` at all).
    """

    here = Path(__file__).resolve()
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=here.parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return here.parents[2]
    common_dir = result.stdout.strip()
    if not common_dir:
        return here.parents[2]
    return (here.parent / common_dir).resolve().parent


def _import_backend(module_name):
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise

    # Developer checkouts commonly keep the three repositories as siblings.
    # Installed packages always win; this fallback only makes that checkout
    # layout usable without mutating the user's environment.
    repository = _repository_root()
    checkout = repository.parent / module_name.replace("_", "-")
    for source in (checkout / "src", checkout / "python"):
        if source.is_dir():
            sys.path.insert(0, str(source))
            try:
                return importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if error.name != module_name:
                    raise
            finally:
                try:
                    sys.path.remove(str(source))
                except ValueError:
                    pass
    raise ModuleNotFoundError(
        f"{module_name} is required by this magnification engine; install it "
        "or choose another engine"
    )


def _require_static_binary_single(
    microlensing, engine, *, allow_orbital_motion=False, allow_parallax=False
):
    unsupported = []
    if microlensing.lens != "binary":
        unsupported.append(f"lens={microlensing.lens!r}")
    if microlensing.source != "single":
        unsupported.append(f"source={microlensing.source!r}")
    if not allow_parallax and microlensing.parallax:
        unsupported.append("parallax=True")
    if not allow_orbital_motion and microlensing.orbital_motion != "static":
        unsupported.append(f"orbital_motion={microlensing.orbital_motion!r}")
    if microlensing.xallarap != "none":
        unsupported.append(f"xallarap={microlensing.xallarap!r}")
    if unsupported:
        raise NotImplementedError(
            f"the {engine} adapter currently supports static binary-lens, "
            "single-source curves; unsupported: " + ", ".join(unsupported)
        )


def _vbm_coordinate_string(ra_deg, dec_deg):
    """Render decimal degrees as VBM's ``"hr:mn:sc deg:pr:sc"`` sexagesimal form."""

    ra_hours = ra_deg / 15.0
    hh = int(ra_hours)
    mm_full = (ra_hours - hh) * 60.0
    mm = int(mm_full)
    ss = (mm_full - mm) * 60.0
    sign = "-" if dec_deg < 0 else ""
    dec_abs = abs(dec_deg)
    dd = int(dec_abs)
    dm_full = (dec_abs - dd) * 60.0
    dm = int(dm_full)
    ds = (dm_full - dm) * 60.0
    return f"{hh:02d}:{mm:02d}:{ss:09.6f} {sign}{dd:02d}:{dm:02d}:{ds:09.6f}"


#: Gauss's gravitational constant squared, ``k**2`` in AU**3 / (Msun * day**2).
#: Kepler's third law here reads ``omega**2 = k**2 * M[Msun] / a[AU]**3``.
_GAUSS_K_SQUARED = 2.959122082855911e-4

#: Standard microlensing constant ``kappa`` (mas/Msun) relating
#: ``thetaE = kappa * M * piE``.
_KAPPA_MAS_PER_MSUN = 8.1429


def _lom_rates_from_q_chart(*, theta_star, rho, pi_en, pi_ee, ds, s, q1, q2):
    """Physically-anchored circular-LOM chart (MB21333's ``_gamma_mapping_q``).

    ``q1, q2`` are unconstrained sampler coordinates (an ordinary
    ``Normal(0, sigma)``-style prior); the orbital rate's *magnitude* is not a
    free parameter but a deterministic consequence of the already-decoded
    physical state: ``thetaE = theta_star / rho`` (mas), ``piE =
    hypot(piEN, piEE)`` (dimensionless), the lens mass ``ml = thetaE /
    kappa / piE`` (Msun), the physical projected separation ``a = s * DL *
    thetaE`` (AU, using ``1/DL = piE * thetaE + 1/DS`` from the parallax
    relation), and Kepler's third law ``omega**2 = k**2 * ml / a**3``.

    ``ds`` is the source distance ``DS`` in kpc (a GAPMOE/galactic_prior
    quantity, not a projected separation).  ``q1, q2`` then set the orbital
    *direction* through a hyperbolic map whose third component
    (``w3``, VBM's ``gamma3``) is a ``sech`` and therefore strictly positive
    everywhere -- this is what avoids the ``w1 = w3 = 0`` degenerate-branch
    NaN-gradient seam of the raw independent-``w1/w2/w3`` parameterization.
    Near ``q1 = q2 = 0`` this reduces to ``(w1, w2, w3) ~= (q1, q2, omega0)``.
    """

    import jax.numpy as jnp

    theta_e = theta_star / rho
    pi_e = jnp.hypot(pi_en, pi_ee)
    ml = theta_e / _KAPPA_MAS_PER_MSUN / pi_e
    orbital_scale = pi_e + 1.0 / (ds * theta_e)
    rate_squared = orbital_scale**3 * ml * _GAUSS_K_SQUARED / s**3
    omega0 = jnp.sqrt(rate_squared)
    x = -q1 / omega0
    y = q2 / omega0
    log_cosh_x = jnp.abs(x) + jnp.log1p(jnp.exp(-2.0 * jnp.abs(x))) - jnp.log(2.0)
    sech_y = 1.0 / jnp.cosh(y)
    omega = omega0 * jnp.exp(-0.5 * log_cosh_x)
    w1 = -omega * sech_y * jnp.tanh(x)
    w2 = omega * jnp.tanh(y)
    w3 = omega * sech_y / jnp.cosh(x)
    return w1, w2, w3


def _kepler_squash_evec(a1, a2, mode):
    """Map unconstrained ``(a1, a2)`` onto the open eccentricity disk.

    Port of MB21333's ``_kepler_squash_evec`` / ``--kepler-e-prior``. Given
    ``a1, a2 ~ iid Normal(0, 1)`` sampler coordinates:

    - ``"thermal"`` (default): ``F_e(e) = e**2``, so ``e_vec`` has an
      isotropic density ``p(e) = 2e`` in the disk -- smooth and linear near
      the origin (the natural "thermal" eccentricity shrinkage prior).
    - ``"uniform_e"``: ``F_e(e) = e``, so ``p(e) = 1`` (equivalently
      ``p(e1, e2) ~ 1/e``) -- flat in eccentricity magnitude, with a mild
      C1 cusp at the origin (the squash Jacobian vanishes at ``a = 0``).
    - ``"direct"``: no squash at all -- ``(a1, a2)`` *are* ``(e1, e2)``, so
      the user's own declared prior on ``e1, e2`` (e.g. ``Normal(0, sigma)``,
      matching MB21333's legacy ``--kepler-e-prior rayleigh``) is the
      physical eccentricity-vector prior directly. moasarc does not port
      MB21333's optional soft ``|e_vec| < 1`` ceiling penalty for this mode
      (a joint function of both components, so it cannot be expressed as a
      per-parameter ``model.prior()`` term) -- pick a prior that already
      decays before ``|e_vec| = 1`` if that matters, e.g. a small enough
      ``sigma``.

    ``"uniform_e"`` is implemented as MB21333's "root-e" construction
    directly: ``h = thermal_squash(a)`` (the same map as the ``"thermal"``
    branch below), then ``e_vec = |h| * h``. This is the literal two-step
    composition MB21333 settled on (verified there to sample efficiently in
    production HMC/MCMC runs), not just a formula that happens to agree with
    it at the level of values.

    Both squashed modes have ``|e_vec| -> 1`` only as ``|a| -> inf`` and
    ``a = 0 -> e_vec = 0`` exactly, so ``orbital_motion="kepler"`` always
    reduces exactly to the circular chart at ``e1 = e2 = 0`` regardless of
    ``mode``.
    """

    import jax.numpy as jnp

    if mode == "direct":
        return a1, a2
    r2 = a1**2 + a2**2
    safe_r2 = jnp.where(r2 > 1e-12, r2, 1.0)
    factor = jnp.where(r2 > 1e-12, -jnp.expm1(-0.5 * r2) / safe_r2, 0.5)
    thermal_scale = jnp.sqrt(factor)
    if mode == "uniform_e":
        h1, h2 = a1 * thermal_scale, a2 * thermal_scale
        h2_sq = jnp.where(r2 > 1e-12, h1**2 + h2**2, 1.0)
        h_norm = jnp.where(r2 > 1e-12, jnp.sqrt(h2_sq), 0.0)
        return h_norm * h1, h_norm * h2
    scale = thermal_scale
    return a1 * scale, a2 * scale


def _lom_kepler_rates_from_q_chart(
    *, theta_star, rho, pi_en, pi_ee, ds, s, alpha, q1, q2, e1_raw, e2_raw,
    eccentricity_chart="thermal",
):
    """Eccentric-LOM chart (MB21333's ``_kepler_natural5``).

    Anchors an in-plane eccentricity vector on top of the circular q-chart's
    instantaneous state at the reference epoch. ``e1_raw, e2_raw`` are the
    declared sampler coordinates, mapped onto the physical eccentricity
    vector by :func:`_kepler_squash_evec` per ``eccentricity_chart``
    (``e1_raw = e2_raw = 0`` <=> circular for every mode). Returns VBM's
    ``(w1, w2, w3, szs, ar)`` Kepler quintuple, computed in closed form (no
    time propagation): ``ar = a / |r0| = (1 + e1) / (1 - e1**2 - e2**2)``.

    At ``e1_raw = e2_raw = 0`` this reduces exactly to
    :func:`_lom_rates_from_q_chart` for the same ``q1, q2`` (verified in
    ``tests/test_lightcurve.py``).

    WARNING -- ``e2 = 0.0`` exactly is a genuine physical coordinate
    singularity, for every ``eccentricity_chart`` mode (including
    ``"direct"``): below, ``e2`` is literally the coefficient of the radial
    (``r_hat``) component of the instantaneous velocity ``v0`` at the
    reference epoch. ``e2 = 0`` therefore means ``v0`` is purely tangential
    at ``t_ref``, which is the exact geometric definition of periapsis or
    apoapsis passage -- and downstream VBM Kepler-trajectory code
    (``autodiff_vbm/_orbital.py``) recomputes the eccentric anomaly there as
    ``arccos`` of a quantity that lands exactly on its +-1 boundary, whose
    derivative diverges, giving a NaN gradient (not just a large one) at
    that exact floating-point value. This is inherited from MB21333's own
    ``_kepler_v0`` chart (identical ``speed*(one_plus_e1*t_hat - e2*r_hat)``
    structure), not a moasarc porting bug, and is unrelated to the
    ``uniform_e``/root-e squash formula -- it is not fixable by changing
    :func:`_kepler_squash_evec`. It is not a continuous blow-up (gradients
    at tiny nonzero ``e2``, e.g. ``1e-6``, are finite and normal-magnitude);
    it only bites at the literal exact value. Never initialize or
    ``model.fixed()`` ``e1, e2`` (or, for ``"direct"``, the physical
    eccentricity vector itself) at a point with ``e2 = 0.0`` exactly under
    ``orbital_motion="kepler"``. In practice this is not a concern for
    ordinary continuous HMC sampling (hitting ``e2 = 0`` exactly has measure
    zero), only for manual/debug initialization.
    """

    import jax.numpy as jnp

    theta_e = theta_star / rho
    pi_e = jnp.hypot(pi_en, pi_ee)
    ml = theta_e / _KAPPA_MAS_PER_MSUN / pi_e
    orbital_scale = pi_e + 1.0 / (ds * theta_e)
    rate_squared = orbital_scale**3 * ml * _GAUSS_K_SQUARED / s**3
    omega0 = jnp.sqrt(rate_squared)
    x = -q1 / omega0

    g1, g2, g3 = _lom_rates_from_q_chart(
        theta_star=theta_star, rho=rho, pi_en=pi_en, pi_ee=pi_ee,
        ds=ds, s=s, q1=q1, q2=q2,
    )
    ca, sa = jnp.cos(alpha), jnp.sin(alpha)
    sinh_x = jnp.sinh(x)
    r0 = jnp.stack([s * ca, s * sa, s * sinh_x])
    r0m = s * jnp.cosh(x)
    v0_circ = s * jnp.stack([g1 * ca - g2 * sa, g1 * sa + g2 * ca, g3])
    gm = rate_squared * s**3

    e1, e2 = _kepler_squash_evec(e1_raw, e2_raw, eccentricity_chart)

    r_hat = r0 / r0m
    t_raw = v0_circ - jnp.dot(v0_circ, r_hat) * r_hat
    t_hat = t_raw / jnp.linalg.norm(t_raw)
    one_plus_e1 = 1.0 + e1
    speed = jnp.sqrt(gm / (r0m * one_plus_e1))
    v0 = speed * (one_plus_e1 * t_hat - e2 * r_hat)

    w1 = jnp.dot(r0[:2], v0[:2]) / s**2
    w2 = (r0[0] * v0[1] - r0[1] * v0[0]) / s**2
    w3 = v0[2] / s
    szs = sinh_x
    ar = (1.0 + e1) / (1.0 - e1**2 - e2**2)
    return w1, w2, w3, szs, ar


class _VbmCurve:
    """VBM-backed magnification.

    ``BinaryLightCurve``/``BinaryLightCurveParallax``/``BinaryLightCurveOrbital``
    are call sites into the *same* batched contour kernel
    (``AutodiffVBM._binary_curve`` / ``binary_mag_from_trajectory``); the
    static path just broadcasts a scalar separation across ``times.shape``
    where the parallax/orbital paths compute a per-epoch ``sep(t)``/offset
    array first. So routing to a parallax or orbital-motion mode here costs
    no extra engine calls and no extra JIT graphs beyond the trajectory
    precompute itself -- moasarc owns only which parameters feed the
    trajectory, never a per-epoch dispatch loop.

    ``pai1, pai2`` map directly onto moasarc's own ``piEN, piEE`` under the
    library's default ``parallaxsystem=1`` (North/East components) -- no
    basis rotation is needed before the engine call. Orbital motion is only
    reachable when ``parallax=True`` (enforced by
    ``MicrolensModel.__post_init__``), because moasarc's LOM chart derives
    the orbital rate from the same parallax vector and ``theta_star`` via
    Kepler's third law; see :func:`_lom_rates_from_q_chart`.
    """

    name = "vbm"

    def __init__(self, microlensing, numerics, *, sky=None):
        _require_static_binary_single(
            microlensing,
            self.name,
            allow_orbital_motion=True,
            allow_parallax=True,
        )
        module = _import_backend("autodiff_vbm")
        self._curve = module.AutodiffVBM()
        if numerics.tol is not None:
            self._curve.Tol = float(numerics.tol)
        if numerics.reltol is not None:
            self._curve.RelTol = float(numerics.reltol)
        self._curve.grad_tol = numerics.grad_tol
        self._finite_source = numerics.finite_source
        self._orbital_motion = microlensing.orbital_motion
        self._eccentricity_chart = microlensing.eccentricity_chart
        self._parallax = bool(microlensing.parallax)
        if self._parallax:
            if sky is None:
                raise ValueError(
                    "parallax=True requires an Event with sky=moasarc.SkyCoord(...)"
                )
            self._curve.SetObjectCoordinates(
                _vbm_coordinate_string(sky.ra_deg, sky.dec_deg)
            )
            self._curve.t0_par_fixed = 1
            self._curve.t0_par = float(microlensing.t_ref)

    def magnification(self, times, values):
        import jax.numpy as jnp

        times = jnp.asarray(times, dtype=jnp.float64)
        if self._finite_source == "finite":
            self._curve.finite_mask = jnp.ones(times.shape, dtype=bool)
        elif self._finite_source == "point":
            self._curve.finite_mask = jnp.zeros(times.shape, dtype=bool)
        else:
            self._curve.finite_mask = None
        base = (
            jnp.log(values["s"]),
            jnp.log(values["q"]),
            values["u0"],
            values["alpha"],
            jnp.log(values["rho"]),
            jnp.log(values["tE"]),
            values["t0"],
        )
        if self._orbital_motion == "static":
            if self._parallax:
                pai = (values["piEN"], values["piEE"])
                parameters = jnp.asarray(base + pai, dtype=jnp.float64)
                return self._curve.BinaryLightCurveParallax(parameters, times)[0]
            parameters = jnp.asarray(base, dtype=jnp.float64)
            return self._curve.BinaryLightCurve(parameters, times)[0]
        # orbital_motion != "static" implies parallax=True (enforced at
        # MicrolensModel construction), so pai1/pai2 are always real here.
        pai_en, pai_ee = values["piEN"], values["piEE"]
        if self._orbital_motion == "kepler":
            w1, w2, w3, szs, ar = _lom_kepler_rates_from_q_chart(
                theta_star=values["theta_star"],
                rho=values["rho"],
                pi_en=pai_en,
                pi_ee=pai_ee,
                ds=values["ds"],
                s=values["s"],
                alpha=values["alpha"],
                q1=values["q1"],
                q2=values["q2"],
                e1_raw=values["e1"],
                e2_raw=values["e2"],
                eccentricity_chart=self._eccentricity_chart,
            )
            orbital = base + (pai_en, pai_ee, w1, w2, w3, szs, ar)
            parameters = jnp.asarray(orbital, dtype=jnp.float64)
            return self._curve.BinaryLightCurveKepler(parameters, times)[0]
        w1, w2, w3 = _lom_rates_from_q_chart(
            theta_star=values["theta_star"],
            rho=values["rho"],
            pi_en=pai_en,
            pi_ee=pai_ee,
            ds=values["ds"],
            s=values["s"],
            q1=values["q1"],
            q2=values["q2"],
        )
        orbital = base + (pai_en, pai_ee, w1, w2, w3)
        parameters = jnp.asarray(orbital, dtype=jnp.float64)
        return self._curve.BinaryLightCurveOrbital(parameters, times)[0]


class _LcbinintCurve:
    name = "lcbinint"

    def __init__(self, microlensing, numerics, limb_darkening):
        _require_static_binary_single(microlensing, self.name)
        module = _import_backend("lcbinint")
        options = numerics._engine_options()
        options.pop("finite_source", None)
        options.pop("grad_tol", None)
        selected = module.Options(jax=True, coordinates="vbm", **options)
        profile = module.LimbDarkening(limb_darkening.c, limb_darkening.d)
        self._curve = module.LightCurve(
            lens="binary",
            source="single",
            limb_darkening=profile,
            options=selected,
        )

    def magnification(self, times, values):
        # The public lcbinint callable deliberately rejects unknown keys.  A
        # model value mapping also contains fluxes and unrelated priors, so
        # pass only physical magnification parameters through the adapter.
        names = ("t0", "tE", "u0", "alpha", "s", "q", "rho")
        return self._curve(times, {name: values[name] for name in names})


def magnification(
    times,
    values,
    *,
    engine="auto",
    limb_darkening=None,
    microlensing=None,
    numerics=None,
    sky=None,
):
    """Evaluate a differentiable magnification curve in physical parameters."""

    selected = engine if isinstance(engine, Engine) else Engine(engine)
    return selected.magnification(
        times,
        values,
        limb_darkening=limb_darkening,
        microlensing=microlensing,
        numerics=numerics,
        sky=sky,
    )


__all__ = ["Engine", "magnification"]
