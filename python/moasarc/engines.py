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

    def curve(self, *, limb_darkening=None, microlensing=None, numerics=None):
        limb_darkening = limb_darkening or LimbDarkening.none()
        microlensing = microlensing or MicrolensModel()
        numerics = numerics or Numerics()
        selected = self.resolve(limb_darkening)
        if selected == "vbm":
            return _VbmCurve(microlensing, numerics)
        return _LcbinintCurve(microlensing, numerics, limb_darkening)

    def magnification(
        self, times, values, *, limb_darkening=None, microlensing=None, numerics=None
    ):
        return self.curve(
            limb_darkening=limb_darkening,
            microlensing=microlensing,
            numerics=numerics,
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


def _require_static_binary_single(microlensing, engine, *, allow_orbital_motion=False):
    unsupported = []
    if microlensing.lens != "binary":
        unsupported.append(f"lens={microlensing.lens!r}")
    if microlensing.source != "single":
        unsupported.append(f"source={microlensing.source!r}")
    if microlensing.parallax:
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


class _VbmCurve:
    """VBM-backed magnification.

    ``BinaryLightCurve``/``BinaryLightCurveOrbital``/``BinaryLightCurveKepler``
    are three call sites into the *same* batched contour kernel
    (``AutodiffVBM._binary_curve`` / ``binary_mag_from_trajectory``); the
    static path just broadcasts a scalar separation across ``times.shape``
    where the orbital paths compute a per-epoch ``sep(t)`` array first. So
    routing to an orbital-motion mode here costs no extra engine calls and no
    extra JIT graphs beyond the trajectory precompute itself -- moasarc owns
    only which parameters feed the trajectory, never a per-epoch dispatch
    loop. Full annual parallax (``pai1``/``pai2``) stays unsupported for now;
    the orbital paths still need target coordinates internally, so a fixed
    placeholder is set and ``pai1 = pai2 = 0`` makes it physically inert.
    """

    name = "vbm"

    def __init__(self, microlensing, numerics):
        _require_static_binary_single(microlensing, self.name, allow_orbital_motion=True)
        module = _import_backend("autodiff_vbm")
        self._curve = module.AutodiffVBM()
        if numerics.tol is not None:
            self._curve.Tol = float(numerics.tol)
        if numerics.reltol is not None:
            self._curve.RelTol = float(numerics.reltol)
        self._curve.grad_tol = numerics.grad_tol
        self._finite_source = numerics.finite_source
        self._orbital_motion = microlensing.orbital_motion
        if self._orbital_motion != "static":
            self._curve.SetObjectCoordinates("00:00:00.00 00:00:00.0")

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
            parameters = jnp.asarray(base, dtype=jnp.float64)
            return self._curve.BinaryLightCurve(parameters, times)[0]
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        orbital = base + (zero, zero, values["w1"], values["w2"], values["w3"])
        if self._orbital_motion == "circular":
            parameters = jnp.asarray(orbital, dtype=jnp.float64)
            return self._curve.BinaryLightCurveOrbital(parameters, times)[0]
        parameters = jnp.asarray(
            orbital + (values["szs"], values["ar"]), dtype=jnp.float64
        )
        return self._curve.BinaryLightCurveKepler(parameters, times)[0]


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
):
    """Evaluate a differentiable magnification curve in physical parameters."""

    selected = engine if isinstance(engine, Engine) else Engine(engine)
    return selected.magnification(
        times,
        values,
        limb_darkening=limb_darkening,
        microlensing=microlensing,
        numerics=numerics,
    )


__all__ = ["Engine", "magnification"]
