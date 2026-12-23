"""Photometric likelihood components for HMC targets."""

from __future__ import annotations

import math

import numpy as np

from .model import LightCurvePrediction
from .obs import LightCurveData
from .photometry import _PhotometricNoise
from .physics import MicrolensModel


class LightCurveLikelihood:
    """Profile or joint Gaussian likelihood for photometric datasets."""

    hmc_compatible = True

    def __init__(
        self,
        data,
        *,
        engine="auto",
        microlensing=None,
        numerics=None,
        likelihood="gaussian",
        reference=None,
        flux_parameterization="baseline_source",
        _noise=None,
        curves=None,
        shared_source=(),
    ):
        if likelihood not in {"profile", "gaussian"}:
            raise ValueError("likelihood must be 'profile' or 'gaussian'")
        self.microlensing = microlensing or MicrolensModel()
        self._terms = tuple(
            curves
            if curves is not None
            else self.microlensing.curves(data, engine=engine, numerics=numerics)
        )
        self.data = tuple(term.data for term in self._terms)
        names = tuple(dataset.name for dataset in self.data)
        self.shared_source = tuple(shared_source)
        if self.shared_source and (likelihood != "profile" or not set(self.shared_source) <= set(names)):
            raise ValueError("shared_source must name datasets with a profile likelihood")
        if likelihood == "profile":
            if reference is not None:
                raise TypeError("reference is only used by joint likelihoods")
        else:
            if reference is None:
                if len(names) != 1:
                    raise ValueError(
                        "joint Gaussian likelihoods require reference='<dataset>'"
                    )
                reference = names[0]
            if reference not in names:
                raise ValueError(
                    f"reference dataset {reference!r} is not present; choose one of "
                    + ", ".join(names)
                )
        self.likelihood = likelihood
        self.reference = reference
        self.flux_parameterization = str(flux_parameterization).lower()
        if self.flux_parameterization not in {"independent", "baseline_source"}:
            raise ValueError(
                "flux_parameterization must be 'independent' or "
                "'baseline_source'"
            )
        # A standalone/profile likelihood has no latent photometric model;
        # keep the data-level error scale fixed in that case.  Model-level
        # Joint model construction supplies the internal residual-scale
        # component; a standalone/profile likelihood keeps data errors fixed.
        self.noise = (
            _PhotometricNoise(explicit=False) if _noise is None else _noise
        )

    @property
    def selected_engines(self):
        return {term.data.name: term.curve.name for term in self._terms}

    @property
    def required_flux_parameters(self):
        if self.likelihood == "profile":
            return tuple(f"Fs_{name}" for name in self.shared_source)
        return tuple(
            name
            for term in self._terms
            for name in (f"Fs_{term.data.name}", f"Fb_{term.data.name}")
        )

    @property
    def required_parameters(self):
        base = ("t0", "tE", "u0", "alpha", "s", "q", "rho")
        physical = tuple(dict.fromkeys(name for term in self._terms
            for name in getattr(getattr(term.curve, 'geometry', None), 'names', base)))
        return (
            physical
            + self.required_flux_parameters
            + self.noise.required_parameters(tuple(data.name for data in self.data))
        )

    def diagnostics(self, *, reset=False):
        del reset
        return {
            "engines": self.selected_engines,
            "likelihood": self.likelihood,
            "reference": self.reference,
            "flux": "profile" if self.likelihood == "profile" else "joint",
            "flux_parameterization": self.flux_parameterization,
            "noise": self.noise.metadata(),
        }

    def noise_parameters(self, values):
        """Decode sampled photometric-noise values for each dataset.

        For the ``absolute_ratio`` route the returned mapping contains
        ``k = error_scale / sigma_star`` and the final-unit additive floor
        ``S = error_scale * error_floor_ratio``.  The conversion is
        diagnostic/post-processing only; it does not add another target term.
        """

        if self.likelihood != "gaussian":
            return {}
        return {
            data.name: self.noise.physical_parameters(data, values)
            for data in self.data
        }

    def suggest_initial_values(self, values):
        """Use one profile solve to initialize a joint Gaussian target."""

        if self.likelihood != "gaussian":
            return {}
        suggestions = {}
        for term in self._terms:
            data = term.data
            magnification = np.asarray(
                term.curve.magnification(data.time, values), dtype=float
            )
            design = np.column_stack((magnification, np.ones_like(magnification)))
            error = np.asarray(self.noise.error(data, values), dtype=float)
            if (
                error.shape != data.flux.shape
                or np.any(~np.isfinite(error))
                or np.any(error <= 0.0)
            ):
                raise ValueError(
                    f"fiducial photometric errors for {data.name!r} must be finite and positive"
                )
            weighted_design = design / error[:, None]
            weighted_flux = data.flux / error
            coefficients, _residuals, rank, _singular = np.linalg.lstsq(
                weighted_design, weighted_flux, rcond=None
            )
            source, blend = coefficients
            if rank < 2:
                raise ValueError(
                    f"cannot initialize Fs/Fb for dataset {data.name!r}: "
                    "the fiducial magnification is rank deficient"
                )
            # A featureless/synthetic dataset can have its constrained optimum
            # at Fs <= 0, outside the positive source-flux chart.  In that case
            # retain the prior-derived positive start while still using the
            # fitted blend.  Informative microlensing data take the fitted path.
            if np.isfinite(source) and source > 0.0:
                suggestions[f"Fs_{data.name}"] = float(source)
            if not np.isfinite(blend):
                raise ValueError(
                    f"cannot initialize Fb_{data.name}: the conditional fit at "
                    "the requested initial model is non-finite"
                )
            suggestions[f"Fb_{data.name}"] = float(blend)
        return suggestions

    @staticmethod
    def _fitted_flux(magnification, flux, weight):
        import jax.numpy as jnp

        weight_sum = jnp.sum(weight)
        mean_magnification = jnp.sum(weight * magnification) / weight_sum
        mean_flux = jnp.sum(weight * flux) / weight_sum
        centered_magnification = magnification - mean_magnification
        variance = jnp.sum(weight * centered_magnification**2)
        covariance = jnp.sum(
            weight * centered_magnification * (flux - mean_flux)
        )
        scale = jnp.maximum(jnp.sum(weight * magnification**2), 1.0)
        identifiable = variance > jnp.finfo(variance.dtype).eps * scale
        safe_variance = jnp.where(identifiable, variance, 1.0)
        source = jnp.where(identifiable, covariance / safe_variance, 0.0)
        blend = mean_flux - source * mean_magnification
        return source, blend

    def _prediction(self, term, values):
        import jax.numpy as jnp

        data = term.data
        time = jnp.asarray(data.time, dtype=jnp.float64)
        observed = jnp.asarray(data.flux, dtype=jnp.float64)
        error = self.noise.error(data, values)
        weight = 1.0 / error**2
        mag = term.curve.magnification(time, values)
        if self.likelihood == "gaussian":
            source = values[f"Fs_{data.name}"]
            blend = values[f"Fb_{data.name}"]
        elif data.name in self.shared_source:
            # Only the intercept is local. The source may also affect A(t).
            source = values[f"Fs_{data.name}"]
            blend = jnp.sum(weight * (observed - source * mag)) / jnp.sum(weight)
        else:
            source, blend = self._fitted_flux(mag, observed, weight)
        predicted = source * mag + blend
        return LightCurvePrediction(time, mag, predicted, source, blend), observed, error

    def log_density(self, values):
        import jax.numpy as jnp

        total = jnp.asarray(0.0, dtype=jnp.float64)
        for term in self._terms:
            prediction, observed, error = self._prediction(term, values)
            residual = (observed - prediction.flux) / error
            total = total - 0.5 * jnp.sum(
                residual**2 + jnp.log(2.0 * math.pi * error**2)
            )
        return total

    def jax_residuals(self, values):
        """Return standardized photometric residuals for chi-square fitting.

        This intentionally omits prior, Jacobian, and Gaussian normalization
        terms.  It is the residual-vector contract consumed by
        ``model.inference.least_squares()``.
        """

        import jax.numpy as jnp

        residuals = []
        for term in self._terms:
            prediction, observed, error = self._prediction(term, values)
            residuals.append(jnp.ravel((observed - prediction.flux) / error))
        return jnp.concatenate(residuals)

    def predictions(self, values):
        return {
            term.data.name: self._prediction(term, values)[0]
            for term in self._terms
        }


class MarginalLightCurveLikelihood:
    """Gaussian likelihood with the photometric nuisance parameters integrated out.

    For each dataset the model is ``y = Fs * A + Fb`` with errors
    ``sigma_i = K * sqrt(q_i**2 + r**2)``, where ``q_i`` is the quoted error
    in units of the dataset reference scale, ``K`` the error scale and ``r``
    the additive floor ratio.  With flat priors on ``Fs`` and ``Fb`` and
    ``p(K) ~ 1/K`` the linear fluxes and ``K`` integrate in closed form,

    ``L(r) ~ prod(q**2 + r**2)**-1/2 |X'WX|**-1/2 RSS**-(N-p)/2``,

    with ``W = diag(1/(q**2 + r**2))``.  The floor ratio ``r`` has a
    ``HalfCauchy(1)`` prior and is integrated by Gauss-Legendre quadrature in
    ``log r``.  Datasets listed in ``sampled_flux`` keep ``Fs`` as a sampled
    parameter (``p = 1``: only ``Fb`` is integrated); the source-radius
    relation needs those fluxes.
    """

    hmc_compatible = True
    likelihood = "marginal"

    def __init__(
        self,
        data,
        *,
        sampled_flux=(),
        jitter_nodes=32,
        jitter_bounds=(1.0e-3, 10.0),
        flux_nodes=None,
        theta_term=None,
        engine="auto",
        microlensing=None,
        numerics=None,
        curves=None,
    ):
        self.microlensing = microlensing or MicrolensModel()
        self._terms = tuple(
            curves
            if curves is not None
            else self.microlensing.curves(data, engine=engine, numerics=numerics)
        )
        self.data = tuple(term.data for term in self._terms)
        names = tuple(dataset.name for dataset in self.data)
        self.sampled_flux = tuple(str(name) for name in sampled_flux)
        unknown = [name for name in self.sampled_flux if name not in names]
        if unknown:
            raise ValueError(
                "sampled_flux datasets are not present: " + ", ".join(unknown)
            )
        low, high = (float(item) for item in jitter_bounds)
        if not 0.0 < low < high:
            raise ValueError("jitter_bounds must satisfy 0 < low < high")
        nodes = int(jitter_nodes)
        if nodes < 2:
            raise ValueError("jitter_nodes must be at least 2")
        x, weight = np.polynomial.legendre.leggauss(nodes)
        half = 0.5 * (math.log(high) - math.log(low))
        log_r = math.log(low) + half * (x + 1.0)
        r = np.exp(log_r)
        # int dr p(r) L(r) = int d(log r) r p(r) L with p = HalfCauchy(1).
        self._r2 = r**2
        self._log_weight = (
            np.log(half * weight) + log_r + math.log(2.0 / math.pi) - np.log1p(r**2)
        )
        # Optional Gauss-Hermite integration over the sampled-flux datasets.  The
        # theta_star relation depends on those fluxes, so its term is folded in
        # here and the integral runs over likelihood x relation jointly.
        self.flux_nodes = None if flux_nodes is None else int(flux_nodes)
        self.theta_term = theta_term
        if self.flux_nodes is not None:
            if self.flux_nodes < 4:
                raise ValueError("flux_nodes must be at least 4")
            if theta_term is None or not self.sampled_flux:
                raise ValueError(
                    "flux_nodes integrates the sampled fluxes jointly with a "
                    "theta_star relation; both must be configured"
                )
            if len(self.sampled_flux) > 3:
                raise ValueError("flux_nodes supports at most three sampled fluxes")
            nodes, weights = np.polynomial.hermite.hermgauss(self.flux_nodes)
            self._gh_x = nodes
            self._gh_log_weight = np.log(weights) + nodes**2 + 0.5 * math.log(2.0)
        self.reference = None
        self.flux_parameterization = "marginal"

    @property
    def selected_engines(self):
        return {term.data.name: term.curve.name for term in self._terms}

    @property
    def required_flux_parameters(self):
        if self.flux_nodes is not None:
            return ()
        return tuple(f"Fs_{name}" for name in self.sampled_flux)

    @property
    def required_parameters(self):
        base = ("t0", "tE", "u0", "alpha", "s", "q", "rho")
        physical = tuple(dict.fromkeys(name for term in self._terms
            for name in getattr(getattr(term.curve, 'geometry', None), 'names', base)))
        extra = (self.theta_term.name,) if self.flux_nodes is not None else ()
        return physical + self.required_flux_parameters + extra

    def diagnostics(self, *, reset=False):
        del reset
        return {
            "engines": self.selected_engines,
            "likelihood": "marginal",
            "sampled_flux": self.sampled_flux,
            "flux_nodes": self.flux_nodes,
            "jitter_nodes": int(self._r2.size),
        }

    def _log_l_by_floor(self, term, values, fs=None):
        """Per-floor-node log marginal likelihood (floor weight included).

        ``fs`` is an optional array of source fluxes for a sampled-flux dataset;
        the result then has shape ``fs.shape + (nodes,)``.
        """

        import jax.numpy as jnp
        from jax.scipy.special import gammaln

        data = term.data
        time = jnp.asarray(data.time, dtype=jnp.float64)
        y = jnp.asarray(data.flux, dtype=jnp.float64)
        q2 = jnp.asarray(data.normalized_flux_err, dtype=jnp.float64) ** 2
        a = term.curve.magnification(time, values)
        count = y.shape[0]
        weight = 1.0 / (q2[None, :] + jnp.asarray(self._r2)[:, None])
        log_variance = jnp.sum(jnp.log(q2[None, :] + jnp.asarray(self._r2)[:, None]), axis=1)
        sum_w = jnp.sum(weight, axis=1)
        if data.name in self.sampled_flux:
            p = 1
            if fs is None:
                fs = values[f"Fs_{data.name}"]
            fs = jnp.asarray(fs, dtype=jnp.float64)
            target = y - fs[..., None] * a
            blend = jnp.tensordot(target, weight.T, axes=1) / sum_w
            resid = target[..., None, :] - blend[..., None]
            log_det = jnp.log(sum_w)
            rss = jnp.sum(weight * resid**2, axis=-1)
        else:
            p = 2
            s_a = jnp.sum(weight * a[None, :], axis=1)
            s_aa = jnp.sum(weight * a[None, :] ** 2, axis=1)
            s_y = jnp.sum(weight * y[None, :], axis=1)
            s_ay = jnp.sum(weight * (a * y)[None, :], axis=1)
            det = s_aa * sum_w - s_a**2
            source = (s_ay * sum_w - s_a * s_y) / det
            blend = (s_aa * s_y - s_a * s_ay) / det
            resid = y[None, :] - source[:, None] * a[None, :] - blend[:, None]
            log_det = jnp.log(det)
            rss = jnp.sum(weight * resid**2, axis=1)
        dof = count - p
        constant = (
            -0.5 * dof * math.log(2.0 * math.pi)
            - math.log(2.0)
            + 0.5 * dof * math.log(2.0)
            + gammaln(0.5 * dof)
        )
        log_l = constant - 0.5 * log_variance - 0.5 * log_det - 0.5 * dof * jnp.log(rss)
        return log_l + jnp.asarray(self._log_weight)

    def _dataset_log_density(self, term, values):
        from jax.scipy.special import logsumexp

        return logsumexp(self._log_l_by_floor(term, values))

    def _flux_grid(self, term, values):
        """Gauss-Hermite centre and scale for ``Fs`` from the (Fs, Fb) fit.

        The fit uses the geometric-mid floor ratio.  Any centre and scale give
        the same integral; this choice only places the nodes on the posterior.
        """

        import jax.numpy as jnp

        data = term.data
        time = jnp.asarray(data.time, dtype=jnp.float64)
        y = jnp.asarray(data.flux, dtype=jnp.float64)
        q2 = jnp.asarray(data.normalized_flux_err, dtype=jnp.float64) ** 2
        a = term.curve.magnification(time, values)
        floor2 = float(np.exp(np.mean(np.log(self._r2))))
        weight = 1.0 / (q2 + floor2)
        sum_w = jnp.sum(weight)
        s_a = jnp.sum(weight * a)
        s_aa = jnp.sum(weight * a * a)
        s_y = jnp.sum(weight * y)
        s_ay = jnp.sum(weight * a * y)
        det = s_aa * sum_w - s_a**2
        source = (s_ay * sum_w - s_a * s_y) / det
        blend = (s_aa * s_y - s_a * s_ay) / det
        rss = jnp.sum(weight * (y - source * a - blend) ** 2)
        variance = rss / (y.shape[0] - 2) * sum_w / det
        return source, jnp.sqrt(variance)

    def _flux_integrated_log_density(self, values):
        import jax.numpy as jnp
        from jax.scipy.special import logsumexp

        order = {name: index for index, name in enumerate(self.sampled_flux)}
        sampled = sorted(
            (term for term in self._terms if term.data.name in self.sampled_flux),
            key=lambda term: order[term.data.name],
        )
        x = jnp.asarray(self._gh_x)
        log_gh = jnp.asarray(self._gh_log_weight)
        rank = len(sampled)
        grids, log_terms = [], []
        for axis, term in enumerate(sampled):
            centre, scale = self._flux_grid(term, values)
            fs = centre + jnp.sqrt(2.0) * scale * x
            positive = fs > 0.0
            fs_safe = jnp.where(positive, fs, centre)
            log_l = logsumexp(self._log_l_by_floor(term, values, fs=fs_safe), axis=-1)
            log_l = log_l + log_gh + jnp.log(scale)
            log_l = jnp.where(positive, log_l, -jnp.inf)
            shape = [1] * rank
            shape[axis] = -1
            grids.append(fs_safe.reshape(shape))
            log_terms.append(log_l.reshape(shape))
        flux_values = dict(values)
        for term, grid in zip(sampled, grids):
            flux_values[f"Fs_{term.data.name}"] = grid
        relation = self.theta_term.log_density(flux_values)
        total = logsumexp(relation + sum(log_terms))
        for term in self._terms:
            if term.data.name not in self.sampled_flux:
                total = total + self._dataset_log_density(term, values)
        return total

    def log_density(self, values):
        import jax.numpy as jnp

        if self.flux_nodes is not None:
            return self._flux_integrated_log_density(values)
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for term in self._terms:
            total = total + self._dataset_log_density(term, values)
        return total

    def suggest_initial_values(self, values):
        """Profile ``Fs`` for the sampled-flux datasets at the fiducial model."""

        suggestions = {}
        if self.flux_nodes is not None:
            return suggestions
        for term in self._terms:
            data = term.data
            if data.name not in self.sampled_flux:
                continue
            magnification = np.asarray(
                term.curve.magnification(data.time, values), dtype=float
            )
            error = np.asarray(data.normalized_flux_err, dtype=float)
            design = np.column_stack((magnification, np.ones_like(magnification)))
            coefficients, _residuals, rank, _singular = np.linalg.lstsq(
                design / error[:, None], data.flux / error, rcond=None
            )
            if rank < 2 or not coefficients[0] > 0.0:
                raise ValueError(
                    f"cannot initialize Fs_{data.name}: the fiducial fit is "
                    "rank deficient or has non-positive source flux"
                )
            suggestions[f"Fs_{data.name}"] = float(coefficients[0])
        return suggestions


__all__ = ["LightCurveLikelihood", "MarginalLightCurveLikelihood"]
