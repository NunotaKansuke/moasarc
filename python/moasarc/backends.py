"""Built-in magnification engines.

Static ``auto`` curves calibrate once and retain a native epoch mask. Curves
with parallax or orbital motion remain on their fully configured lcbinint
object; forced ``vbm`` receives root-solve-free geometry from that object.
"""

from __future__ import annotations

import numpy as np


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
        self._router_available = mode in {"auto", "vbm"} and _native_vbm_available()
        if mode == "vbm" and not self._router_available:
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
            if self._router_available and self._physics.lens == "binary" and self._physics.source == "single":
                # Geometry must come from the dataset-owned LightCurve: the
                # C options struct alone cannot carry sky coordinates or a
                # space-observatory ephemeris.  Passing only Options here used
                # to silently drop parallax and orbital-motion context.
                if (self.mode == "auto" and not self._physics.parallax
                        and self._physics.orbital_motion == "static"):
                    native_options = lcbinint.Options(**{
                        name: value for name, value in options.items() if name in {
                            "param_type", "coordinates", "source_bins", "nbin", "caustic_bins",
                            "grid_ratio", "mode", "inverse_ray_grid", "adaptive_hex_threshold",
                            "hex_tol", "point_source_threshold", "hexadecapole_threshold",
                            "polar_source_bins", "polar_nbin", "polar_grid_ratio",
                            "xallarap_param_type", "parallax_mode", "max_source_bins",
                            "finite_source_tol", "finite_source_reltol", "tol", "reltol",
                        }
                    })
                    from . import _moasarc
                    router = _moasarc.native.make_lcbinint_router(native_options, self.mode)
                    self._cache[key] = _NativeRouterCurve(
                        lcbinint, router,
                        None if limb_darkening is None else (
                            limb_darkening.c, limb_darkening.d
                        ),
                    )
                elif self.mode == "vbm":
                    self._cache[key] = _NativeVBMCurve(
                        lcbinint, lcbinint.LightCurve(**options), self.mode
                    )
                else:
                    # A mixed native mask cannot be correct without carrying
                    # the dataset's space ephemeris. Prefer the configured
                    # lcbinint curve for higher-order auto models.
                    self._cache[key] = lcbinint.LightCurve(**options)
            else:
                self._cache[key] = lcbinint.LightCurve(**options)
        return self._cache[key]

    def diagnostics(self, *, reset=False):
        result = {
            "engine": self.mode,
            "vbm_calls": 0,
            "vbm_failures": 0,
        }
        for curve in self._cache.values():
            if isinstance(curve, (_NativeRouterCurve, _NativeVBMCurve)):
                stats = curve.diagnostics(reset=reset)
                result["vbm_calls"] += int(stats["calls"])
                result["vbm_failures"] += int(stats["failures"])
        return result


class _NativeRouterCurve:
    """Small Python facade around the native, dataset-owned router."""

    def __init__(self, lcbinint, router, limb_darkening=None):
        self._lcbinint = lcbinint
        self._router = router
        self._limb_darkening = limb_darkening

    def _parameters(self, row):
        value = row if isinstance(row, self._lcbinint.Parameters) else self._lcbinint.Parameters(**row)
        if self._limb_darkening is not None:
            value.limb_darkening_c, value.limb_darkening_d = self._limb_darkening
        return value

    def magnification(self, times, parameters):
        return self.magnification_batch(times, [parameters])[0]

    __call__ = magnification

    def magnification_batch(self, times, parameter_rows):
        from . import _moasarc

        return _moasarc.native.router_magnification_batch(
            self._router, np.asarray(times, dtype=float),
            [self._parameters(row) for row in parameter_rows],
        )

    def diagnostics(self, count=None, reset=False):
        from . import _moasarc

        return _moasarc.native.router_diagnostics(
            self._router, 0 if count is None else count, reset
        )


class _NativeVBMCurve:
    """VBM magnification fed by a fully configured lcbinint trajectory."""

    def __init__(self, lcbinint, geometry_curve, mode):
        self._lcbinint = lcbinint
        self._geometry_curve = geometry_curve
        self._mode = mode
        self._calls = 0

    def _parameters(self, row):
        return row if isinstance(row, self._lcbinint.Parameters) else self._lcbinint.Parameters(**row)

    def magnification(self, times, parameters):
        return self.magnification_batch(times, [parameters])[0]

    __call__ = magnification

    def magnification_batch(self, times, parameter_rows):
        from . import _moasarc

        times = np.asarray(times, dtype=float)
        output = []
        for row in parameter_rows:
            geometry = self._geometry_curve.finite_source_geometry(
                times, self._parameters(row)
            )
            output.append(_moasarc.native.vbm_magnification_geometry(
                np.asarray(geometry.separation), np.asarray(geometry.mass_ratio),
                np.asarray(geometry.source_x), np.asarray(geometry.source_y),
                np.asarray(geometry.source_radius),
                np.asarray(geometry.limb_darkening_c),
                np.asarray(geometry.limb_darkening_d),
                np.asarray(geometry.absolute_tolerance),
                np.asarray(geometry.relative_tolerance),
            ))
            self._calls += len(times)
        return np.asarray(output)

    def diagnostics(self, count=None, reset=False):
        result = {
            "calls": self._calls,
            "failures": 0,
            "mask": None if count is None else np.ones(count, dtype=bool),
        }
        if reset:
            self._calls = 0
        return result


__all__ = ["available_engines", "create_engine"]
