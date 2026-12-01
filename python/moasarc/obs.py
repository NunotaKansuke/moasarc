"""Backend-neutral observational data and coordinate containers."""

from __future__ import annotations

import math

import numpy as np


def _sexagesimal(value):
    text = str(value).strip().replace(" ", ":")
    sign = -1.0 if text.startswith("-") else 1.0
    text = text.lstrip("+-")
    fields = text.split(":")
    if len(fields) != 3:
        raise ValueError(f"invalid sexagesimal angle {value!r}")
    degree, minute, second = map(float, fields)
    return sign * (degree + minute / 60.0 + second / 3600.0)


class SkyCoord:
    """Event sky position stored in ICRS-like degrees."""

    def __init__(self, ra, dec, *, unit="deg"):
        if isinstance(ra, str):
            ra_deg = 15.0 * abs(_sexagesimal(ra))
        else:
            ra_deg = float(ra) * (15.0 if unit == "hours" else 1.0)
        dec_deg = _sexagesimal(dec) if isinstance(dec, str) else float(dec)
        if unit not in {"deg", "hours"}:
            raise ValueError("unit must be 'deg' or 'hours'")
        if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
            raise ValueError("sky coordinates must be finite")
        if not -90.0 <= dec_deg <= 90.0:
            raise ValueError("declination must be between -90 and 90 degrees")
        self.ra_deg = ra_deg % 360.0
        self.dec_deg = dec_deg

    def __repr__(self):
        return f"<SkyCoord ra={self.ra_deg:.6f} dec={self.dec_deg:.6f} deg>"


class Site:
    """Ground position or space-observatory ephemeris."""

    def __init__(self, kind, *args):
        kind = str(kind).lower()
        if kind not in {"ground", "space"}:
            raise ValueError("site kind must be 'ground' or 'space'")
        self.kind = kind
        self.lat_deg = self.lon_deg = None
        self.table = None
        if kind == "ground":
            if len(args) not in {0, 2}:
                raise TypeError("Site('ground') accepts optional latitude, longitude")
            if args:
                self.lat_deg, self.lon_deg = map(float, args)
                if not (math.isfinite(self.lat_deg) and math.isfinite(self.lon_deg)):
                    raise ValueError("ground coordinates must be finite")
        else:
            if len(args) > 1:
                raise TypeError("Site('space') accepts one ephemeris table")
            table = np.empty((0, 4)) if not args else np.asarray(args[0], dtype=float)
            if table.ndim != 2 or table.shape[1] != 4:
                raise ValueError(
                    "space table must have columns JD, RA_deg, Dec_deg, distance_AU"
                )
            if len(table) and (
                np.any(~np.isfinite(table)) or np.any(np.diff(table[:, 0]) <= 0.0)
            ):
                raise ValueError("space ephemeris must be finite and time ordered")
            self.table = np.ascontiguousarray(table)

    def __repr__(self):
        if self.kind == "space":
            return f"<Site kind='space' rows={len(self.table)}>"
        return f"<Site kind='ground' lat={self.lat_deg} lon={self.lon_deg}>"


class LightCurveData:
    """One photometric dataset with error renormalization metadata.

    ``flux_err`` is the quoted error supplied by the caller.  In addition to
    the legacy fixed ``effective_flux_err`` array, keep a dimensionless copy
    relative to the geometric-mean quoted error.  The latter lets a joint
    likelihood infer an absolute error scale and an additive-floor fraction
    without mixing the flux units of different datasets.
    """

    def __init__(
        self,
        time,
        flux,
        flux_err,
        *,
        name="",
        band="",
        observatory="",
        site=None,
        limb_darkening=None,
        k=1.0,
        emin=0.0,
    ):
        self.time = np.ascontiguousarray(time, dtype=float)
        self.flux = np.ascontiguousarray(flux, dtype=float)
        self.flux_err = np.ascontiguousarray(flux_err, dtype=float)
        if any(array.ndim != 1 for array in (self.time, self.flux, self.flux_err)):
            raise ValueError("time, flux, and flux_err must be one-dimensional")
        if not (len(self.time) == len(self.flux) == len(self.flux_err)):
            raise ValueError("time, flux, and flux_err must have equal lengths")
        if not len(self.time):
            raise ValueError("LightCurveData must not be empty")
        if np.any(~np.isfinite(self.time)) or np.any(~np.isfinite(self.flux)):
            raise ValueError("time and flux must be finite")
        self.k = float(k)
        self.emin = float(emin)
        if not math.isfinite(self.k) or self.k <= 0.0:
            raise ValueError("k must be finite and positive")
        if not math.isfinite(self.emin) or self.emin < 0.0:
            raise ValueError("emin must be finite and non-negative")
        if np.any(~np.isfinite(self.flux_err)) or np.any(self.flux_err <= 0.0):
            raise ValueError("flux errors must be finite and positive")
        self.error_reference = float(np.exp(np.mean(np.log(self.flux_err))))
        self.normalized_flux_err = np.ascontiguousarray(
            self.flux_err / self.error_reference
        )
        self.effective_flux_err = self.k * np.sqrt(
            self.flux_err**2 + self.emin**2
        )
        self.weight = 1.0 / self.effective_flux_err**2
        self.name = str(name or "data")
        self.band = str(band)
        self.observatory = str(observatory)
        if site is not None and not isinstance(site, Site):
            raise TypeError("site must be a moasarc.Site")
        self.site = site
        if limb_darkening is not None:
            from .physics import LimbDarkening

            if not isinstance(limb_darkening, LimbDarkening):
                raise TypeError("limb_darkening must be moasarc.LimbDarkening")
        self.limb_darkening = limb_darkening

    @property
    def size(self):
        return len(self.time)

    def __len__(self):
        return self.size

    def __repr__(self):
        return f"<LightCurveData name={self.name!r} n={self.size}>"


class Event:
    """Named collection of observational datasets."""

    def __init__(self, name="", *, sky=None):
        if sky is not None and not isinstance(sky, SkyCoord):
            raise TypeError("sky must be a moasarc.SkyCoord")
        self.name = str(name)
        self.sky = sky
        self._datasets = []

    def add(self, data):
        if not isinstance(data, LightCurveData):
            raise TypeError("Event.add() requires moasarc.LightCurveData")
        if any(existing.name == data.name for existing in self._datasets):
            raise ValueError(f"duplicate dataset name {data.name!r}")
        self._datasets.append(data)
        return self

    @property
    def size(self):
        return len(self._datasets)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return self._datasets[index]

    def __iter__(self):
        return iter(self._datasets)

    def __repr__(self):
        return f"<Event name={self.name!r} datasets={self.size}>"


__all__ = ["Event", "LightCurveData", "Site", "SkyCoord"]
