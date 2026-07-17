"""Built-in magnification engines.

``auto`` calibrates once on the first parameter position and retains the
resulting native epoch routing mask. Python never loops over epochs or rows.
"""

from __future__ import annotations


def _native_vbm_available():
    try:
        from . import _moasarc
    except ImportError:
        return False
    return bool(getattr(_moasarc.native, "has_vbm", False))


def available_engines():
    engines = ["auto", "lcbinint"]
    if _native_vbm_available():
        engines.append("vbm")
    return tuple(engines)


def create_engine(name, *, event=None, physics=None, options=None):
    name = str(name).lower()
    if name not in {"auto", "lcbinint", "vbm"}:
        raise ValueError(
            f"unknown magnification engine {name!r}; available: {available_engines()}"
        )
    if name == "vbm" and not _native_vbm_available():
        raise ImportError(
            "engine='vbm' requires a moasarc build with VBMicrolensing"
        )
    return _LcbinintEngine(
        mode=name, event=event, physics=physics, options=options
    )


class _LcbinintEngine:
    def __init__(self, *, mode, event=None, physics=None, options=None):
        self.mode = mode
        self._lcbinint = None
        self._options = dict(options or {})
        self._event = event
        if physics is None:
            from .physics import Microlensing

            physics = Microlensing()
        if mode in {"auto", "vbm"} and physics.lens != "binary":
            if mode == "vbm":
                raise ValueError("engine='vbm' currently supports binary lenses only")
        coordinates = self._options.get(
            "coordinates", self._options.get("param_type", "vbm")
        )
        if mode in {"auto", "vbm"} and coordinates not in {
            "auto", "vbm", "vbbl", "standard"
        }:
            raise ValueError(
                "auto/vbm routing requires VBM-compatible coordinates"
            )
        self._options.setdefault("coordinates", "vbm")
        self._physics = physics
        self._cache = {}
        self._contour = None
        if mode in {"auto", "vbm"} and _native_vbm_available():
            from . import _moasarc

            self._contour = _moasarc.native.make_vbm_contour_engine()
        if mode == "vbm" and self._contour is None:
            raise ImportError("native VBMicrolensing bridge is unavailable")

    def _require_lcbinint(self):
        if self._lcbinint is None:
            try:
                import lcbinint
            except ImportError as exc:
                raise ImportError(
                    f"engine={self.mode!r} requires the optional lcbinint package"
                ) from exc
            self._lcbinint = lcbinint
        return self._lcbinint

    def _sky(self):
        sky = self._options.get("sky")
        if sky is None and self._event is not None:
            sky = getattr(self._event, "sky", None)
        if sky is None:
            return None
        native_type = self._require_lcbinint().obs.SkyCoord
        if isinstance(sky, native_type):
            return sky
        return native_type(sky.ra_deg, sky.dec_deg)

    def _site(self, site):
        if site is None:
            return None
        native_type = self._require_lcbinint().obs.Site
        if isinstance(site, native_type):
            return site
        if site.kind == "space":
            return native_type("space", site.table)
        if site.lat_deg is None:
            return native_type("ground")
        return native_type("ground", site.lat_deg, site.lon_deg)

    def for_dataset(self, dataset):
        lcbinint = self._require_lcbinint()
        metadata = getattr(dataset, "metadata", None)
        if metadata is None:
            # Accept both LightCurveLikelihood's normalized Dataset wrapper
            # and the public moasarc.LightCurveData object directly.
            metadata = dataset
        site = getattr(metadata, "site", None)
        limb_darkening = getattr(metadata, "limb_darkening", None)
        key = (
            id(metadata),
            id(site),
            None if limb_darkening is None else limb_darkening.c,
            None if limb_darkening is None else limb_darkening.d,
        )
        if key not in self._cache:
            options = dict(self._options)
            options.pop("sky", None)
            options.update(
                lens=self._physics.lens,
                source=self._physics.source,
                parallax=self._physics.parallax,
                terrestrial=self._physics.terrestrial,
                orbital_motion=self._physics.orbital_motion,
                xallarap=self._physics.xallarap,
            )
            if self._physics.t_ref is not None:
                options["t_ref"] = float(self._physics.t_ref)
            sky = self._sky()
            native_site = self._site(site)
            if sky is not None:
                options["sky"] = sky
            if native_site is not None:
                options["site"] = native_site
            if limb_darkening is not None:
                options["limb_darkening"] = lcbinint.LimbDarkening(
                    limb_darkening.c, limb_darkening.d
                )
            if self._contour is not None and self._physics.lens == "binary":
                options["external_contour"] = self._contour
                options["external_contour_mode"] = (
                    "sticky_auto" if self.mode == "auto" else "forced"
                )
            self._cache[key] = lcbinint.LightCurve(**options)
        return self._cache[key]

    def diagnostics(self, *, reset=False):
        result = {
            "engine": self.mode,
            "vbm_calls": 0,
            "vbm_failures": 0,
        }
        if self._contour is not None:
            from . import _moasarc

            stats = _moasarc.native.vbm_contour_stats(self._contour, reset)
            result["vbm_calls"] = int(stats["calls"])
            result["vbm_failures"] = int(stats["failures"])
        return result


__all__ = ["available_engines", "create_engine"]
