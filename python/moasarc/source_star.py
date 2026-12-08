"""Composable stellar-model building blocks.

The public ``StellarModel`` class is a small library namespace.  Its helpers
return ordinary callables that can be registered with ``BayesModel``; a
``StellarModel`` instance is never part of a Bayesian model configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import inspect
from typing import Callable, NamedTuple

import numpy as np


# CMD 3.9 Roman2024, Vega magnitudes (mean WFI effective area, March 2024).
ROMAN_ISOCHRONE_TABLE = Path(__file__).with_name("data") / "parsec_roman2024.txt"
ROMAN_AB_MINUS_VEGA = {
    "F062": 0.14585973, "F087": 0.49776147, "F106": 0.66927974, "F129": 0.96410804,
    "F146": 1.03059436, "F158": 1.30979096, "F184": 1.57079255, "F213": 1.83150588,
}


def _relation_callable(relation, source_flux):
    method = getattr(relation, "log_center_and_sigma", None)
    if method is not None:
        return method(source_flux)

    try:
        signature = inspect.signature(relation)
    except (TypeError, ValueError):
        return relation(source_flux)
    parameters = signature.parameters
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return relation(**source_flux)
    if len(parameters) == 1:
        parameter = next(iter(parameters.values()))
        if parameter.name in {"source_flux", "source_fluxes", "fluxes", "values"}:
            return relation(source_flux)
    kwargs = {
        parameter.name: source_flux[parameter.name]
        for parameter in parameters.values()
        if parameter.kind
        in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        and parameter.name in source_flux
    }
    missing = [
        parameter.name
        for parameter in parameters.values()
        if parameter.kind
        in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        and parameter.default is inspect.Parameter.empty
        and parameter.name not in kwargs
    ]
    if missing:
        raise TypeError(
            "theta-star relation requires source-flux labels not present in the "
            "Event: " + ", ".join(missing)
        )
    return relation(**kwargs)


def log_radius_density(relation, log_theta_mas, source_flux):
    """Conditional log density per d ln(theta_star / mas), given true source fluxes.

    For standalone photometric posterior draws, evaluate once per joint draw
    and average the densities (logsumexp for log densities).
    """
    import jax.numpy as jnp

    evaluate = getattr(relation, "log_radius_density", None)
    if evaluate is not None:
        return evaluate(log_theta_mas, source_flux)
    centre, sigma = _relation_callable(relation, source_flux)
    valid = jnp.isfinite(centre) & jnp.isfinite(sigma) & (sigma > 0)
    safe_sigma = jnp.where(valid, sigma, 1.0)
    z = (jnp.asarray(log_theta_mas) - jnp.where(valid, centre, 0.0)) / safe_sigma
    density = -0.5 * z**2 - jnp.log(safe_sigma) - 0.5 * np.log(2 * np.pi)
    return jnp.where(valid, density, -jnp.inf)


def marginal_log_radius_density(relation, log_theta_mas, source_flux_draws):
    """Average the conditional over equally weighted, paired photometric draws.

    Each dataset maps to a one-dimensional array. Entry i in every array
    must come from the same posterior draw to preserve colour correlations.
    """
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp

    draws = {key: jnp.asarray(values) for key, values in source_flux_draws.items()}
    shapes = {values.shape for values in draws.values()}
    if len(shapes) != 1:
        raise ValueError("supply paired one-dimensional flux draws of equal length")
    shape = shapes.pop()
    if len(shape) != 1 or shape[0] == 0:
        raise ValueError("supply at least one draw per dataset")
    densities = jax.vmap(lambda flux: log_radius_density(relation, log_theta_mas, flux))(draws)
    return logsumexp(densities, axis=0) - np.log(shape[0])


class ThetaStarEstimate(NamedTuple):
    """Median, standard deviation and equal-tailed interval, all in mas."""

    median_mas: float
    std_mas: float
    p16_mas: float
    p84_mas: float


def _band_names(bands, count):
    if isinstance(bands, str):
        raise ValueError("bands must contain one name per column")
    names = tuple(bands)
    if (len(names) != count or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != count):
        raise ValueError(f"bands must contain {count} distinct nonempty band names in column order")
    return names


def theta_star_from_cmd(colour0, mag0, *, bands, relation, cmd_covariance=None):
    """Summarize an explicitly chosen stellar relation at dereddened (A-B, B).

    Supply the observing bands (A, B) in the calibration's magnitude system.
    Measurement covariance is in these CMD coordinates (mag squared).
    """
    from scipy.optimize import brentq
    from scipy.special import ndtr, ndtri

    bands = _band_names(bands, 2)
    cmd = np.asarray([colour0, mag0], dtype=float)
    if cmd.shape != (2,) or not np.isfinite(cmd).all():
        raise ValueError("colour0 and mag0 must be finite scalars")
    cov = np.zeros((2, 2)) if cmd_covariance is None else np.asarray(cmd_covariance, dtype=float)
    if (cov.shape != (2, 2) or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T, atol=0) or np.linalg.eigvalsh(cov)[0] < 0):
        raise ValueError("cmd_covariance must be a positive semidefinite symmetric 2x2 matrix")

    components = getattr(relation, "_cmd_components", None)
    if not callable(components):
        raise TypeError("relation must support CMD evaluation, e.g. StellarModel.surface_brightness() or StellarModel.isochrone(...)")
    if relation.bands != bands:
        raise ValueError(f"CMD bands {bands!r} must match relation bands {relation.bands!r} in order")
    centres, log_weights, variance = components(cmd, cov if cmd_covariance is not None else None)
    centres = np.asarray(centres, dtype=float)
    weights = np.exp(np.asarray(log_weights, dtype=float))
    weights /= weights.sum()

    sigma = np.sqrt(variance)
    def quantile(p):
        offset = sigma * ndtri(p)
        lo, hi = centres.min() + offset, centres.max() + offset
        if lo == hi:
            return np.exp(lo)
        # Pad the analytic bounds to accommodate rounding at dominant components.
        root = brentq(lambda x: weights @ ndtr((x-centres)/sigma) - p,
                      lo - sigma, hi + sigma)
        return np.exp(root)

    means = np.exp(centres + variance / 2)
    std = np.sqrt(weights @ (means**2 * np.expm1(variance) + (means - weights @ means)**2))
    return ThetaStarEstimate(quantile(.5), std, quantile(.16), quantile(.84))


_VI_SLOPE = 0.41968496


def _source_photometry(callback, flux):
    if callback is None:
        raise ValueError("source_photometry is required to evaluate a relation on source fluxes")
    return callback(flux)


@dataclass(frozen=True)
class _SurfaceBrightness:
    source_photometry: Callable | None
    a0: float
    a1: float
    intrinsic_ln_scatter: float
    bands = ("V", "I")

    def _evaluate(self, colour, magnitude):
        return StellarModel.surface_brightness_relation(
            colour, magnitude, a0=self.a0, a1=self.a1,
            intrinsic_ln_scatter=self.intrinsic_ln_scatter,
        )

    def __call__(self, source_flux):
        return self._evaluate(*_source_photometry(self.source_photometry, source_flux))

    def _cmd_components(self, cmd, covariance):
        centre, sigma = self._evaluate(*cmd)
        variance = float(sigma)**2
        if covariance is not None:
            slope = np.log(10.) * np.array([self.a1, -0.2])
            variance += slope @ covariance @ slope
        return [float(centre)], [0.0], variance

    def metadata(self):
        return {"kind": "surface_brightness", "a0": self.a0, "a1": self.a1,
                "intrinsic_ln_scatter": self.intrinsic_ln_scatter,
                "source_photometry": "user_callable" if self.source_photometry is not None else None}


class StellarModel:
    """Factories for source-star model functions.

    The class is intentionally a library facade rather than a component to
    pass to :class:`~moasarc.BayesModel`.  Users can use one of these
    factories for a standard stellar relation, or write and register an
    ordinary function directly when calibration or extinction handling is
    dataset-specific.
    """

    @staticmethod
    def isochrone(source_photometry=None, *, absolute_magnitudes, radius_rsun,
                  weights, magnitude_covariance, bands=None):
        """Build a conditional angular-radius model from stellar grid rows.

        source_photometry maps latent dataset fluxes to a dereddened magnitude
        vector in the same bands, order and system as absolute_magnitudes.
        Supply bands in column order to use the grid with theta_star_from_cmd.
        Rows have explicit probability masses (including grid cell volumes).
        The shared positive-definite covariance is in mag squared. In joint
        fits it describes stellar-model scatter, excluding measurement noise.
        """
        return IsochroneRadius(source_photometry, absolute_magnitudes,
                               radius_rsun, weights, magnitude_covariance, bands=bands)

    @staticmethod
    def surface_brightness_relation(
        source_vi0,
        source_i0,
        *,
        a0=0.5014135,
        a1=_VI_SLOPE,
        intrinsic_ln_scatter=0.051,
    ):
        """Return conditional log-theta parameters from dereddened photometry.

        The adopted relation is

        ``log10(2 theta_star / mas) = a0 + a1 * (V-I)_S,0 - 0.2 * I_S,0``.

        The return value is ``(log_centre, log_sigma)`` for the conditional
        distribution of ``theta_star`` in mas.  Instrumental-flux calibration
        and red-clump dereddening deliberately happen outside this formula.
        """

        import jax.numpy as jnp

        if (
            isinstance(intrinsic_ln_scatter, (int, float))
            and intrinsic_ln_scatter <= 0
        ):
            raise ValueError("intrinsic_ln_scatter must be positive")
        log10_two_theta = a0 + a1 * source_vi0 - 0.2 * source_i0
        log_centre = jnp.log(0.5) + jnp.log(10.0) * log10_two_theta
        return log_centre, jnp.asarray(intrinsic_ln_scatter)

    @staticmethod
    def surface_brightness(
        source_photometry=None,
        *,
        a0=0.5014135,
        a1=_VI_SLOPE,
        intrinsic_ln_scatter=0.051,
    ):
        """Build a ``theta_star`` function from source photometry.

        ``source_photometry`` is called with the source-flux mapping supplied
        by ``BayesModel.theta_star`` and must return the dereddened pair
        ``(V-I, I)``.  Keeping that callback outside moasarc makes arbitrary
        calibration and red/dereddening code straightforward to express.

        The returned callable produces ``(log_centre, log_sigma)`` in the
        format accepted by ``model.theta_star(...)``.
        """

        if source_photometry is not None and not callable(source_photometry):
            raise TypeError("source_photometry must be callable")
        if not np.isfinite([a0, a1, intrinsic_ln_scatter]).all() or intrinsic_ln_scatter <= 0:
            raise ValueError("calibration coefficients must be finite and intrinsic_ln_scatter positive")
        return _SurfaceBrightness(source_photometry, a0, a1, intrinsic_ln_scatter)


class IsochroneRadius:
    """Normalized grid mixture in x = ln(angular radius / mas).

    For each star, predicted magnitudes equal its magnitudes at one mas
    minus (5 / ln 10) * x. A flat reference prior in x and Gaussian scatter
    in magnitudes permit analytic conditioning and marginalization of scale.
    """

    def __init__(self, source_photometry, absolute_magnitudes, radius_rsun,
                 weights, magnitude_covariance, *, bands=None):
        from scipy.linalg import solve_triangular

        if source_photometry is not None and not callable(source_photometry):
            raise TypeError("source_photometry must map source fluxes to magnitudes")
        self.source_photometry = source_photometry
        mags = np.asarray(absolute_magnitudes, dtype=float)
        radii = np.asarray(radius_rsun, dtype=float)
        mass = np.asarray(weights, dtype=float)
        cov = np.asarray(magnitude_covariance, dtype=float)
        if mags.ndim != 2 or min(mags.shape) == 0 or not np.isfinite(mags).all():
            raise ValueError("absolute_magnitudes must be a finite stars-by-bands matrix")
        n, self.nbands = mags.shape
        self.bands = None if bands is None else _band_names(bands, self.nbands)
        if radii.shape != (n,) or not np.isfinite(radii).all() or np.any(radii <= 0):
            raise ValueError("radius_rsun must contain one positive finite radius per row")
        if mass.shape != (n,) or not np.isfinite(mass).all() or np.any(mass < 0) or not np.any(mass > 0):
            raise ValueError("weights must be nonnegative finite row masses with positive sum")
        if cov.shape != (self.nbands, self.nbands) or not np.isfinite(cov).all() or not np.allclose(cov, cov.T, atol=0):
            raise ValueError("magnitude_covariance must be a finite symmetric band covariance")
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("magnitude_covariance must be positive definite") from exc
        self.whiten = solve_triangular(chol, np.eye(self.nbands), lower=True)
        # A solar radius at 10 pc subtends 0.465046726 mas.
        keep = mass > 0
        unit_mags = mags[keep] + 5 * np.log10(0.465046726 * radii[keep, None])
        self.templates = unit_mags @ self.whiten.T
        self.log_weights = np.log(mass[keep])
        self.direction = self.whiten @ np.full(self.nbands, 5 / np.log(10))
        self.variance = 1 / np.dot(self.direction, self.direction)

    def _components(self, magnitudes, extra_covariance=None):
        import jax.numpy as jnp
        from jax.nn import log_softmax

        magnitudes = jnp.asarray(magnitudes)
        if magnitudes.shape != (self.nbands,):
            raise ValueError("provide one magnitude per grid band, in grid order")
        residual = self.templates - self.whiten @ magnitudes
        direction, variance = self.direction, self.variance
        if extra_covariance is not None:
            # Original coordinates are whitened by the model covariance.
            from scipy.linalg import solve_triangular
            total = np.eye(self.nbands) + self.whiten @ extra_covariance @ self.whiten.T
            transform = solve_triangular(np.linalg.cholesky(total), np.eye(self.nbands), lower=True)
            residual = residual @ transform.T
            direction = transform @ direction
            variance = 1 / (direction @ direction)
        centres = (residual @ direction) * variance
        colour_residual = residual - centres[:, None] * direction
        logits = self.log_weights - 0.5 * jnp.sum(colour_residual**2, axis=1)
        return centres, log_softmax(logits), variance

    def _cmd_components(self, cmd, covariance):
        to_bands = np.array([[1., 1.], [0., 1.]])
        band_cov = None if covariance is None else to_bands @ covariance @ to_bands.T
        return self._components(to_bands @ cmd, band_cov)

    def log_density_at_magnitudes(self, log_theta_mas, magnitudes):
        """Evaluate the conditional in d ln(theta / mas) for one magnitude vector."""
        import jax.numpy as jnp
        from jax.scipy.special import logsumexp

        centres, log_weights, _ = self._components(magnitudes)
        delta = jnp.asarray(log_theta_mas)[..., None] - centres
        return logsumexp(log_weights - 0.5 * delta**2 / self.variance, axis=-1) - (
            0.5 * np.log(2 * np.pi * self.variance)
        )

    def log_radius_density(self, log_theta_mas, source_flux):
        return self.log_density_at_magnitudes(log_theta_mas, _source_photometry(self.source_photometry, source_flux))

    def initial_log_radius(self, source_flux):
        import jax.numpy as jnp

        centres, weights, _ = self._components(_source_photometry(self.source_photometry, source_flux))
        return centres[jnp.argmax(weights)]

    def metadata(self):
        return {"kind": "isochrone", "grid_rows": len(self.templates), "bands": self.nbands,
                "measure": "d_ln_theta_mas"}


__all__ = ["theta_star_from_cmd", "ThetaStarEstimate", "ROMAN_ISOCHRONE_TABLE", "ROMAN_AB_MINUS_VEGA", "StellarModel", "IsochroneRadius", "log_radius_density", "marginal_log_radius_density"]
