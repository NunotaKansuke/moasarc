"""Common-latent residual Gaussian-process observation model for HMC targets.

This mirrors the MB21333 champion driver's ``common_latent`` block: one
quasiseparable GP is stretched over every dataset's epochs on a shared time
axis, the per-dataset residual is divided by its flux loading ``D_i(t)`` so a
single dimensionless latent process describes all bands, and the exact
``-sum log D_i`` Jacobian carries the likelihood back to flux space.  The GP
*replaces* the diagonal Gaussian likelihood -- it is the observation model,
not an add-on term.
"""

from __future__ import annotations

import math

import numpy as np

from .lightcurve import LightCurveLikelihood

#: Supported quasiseparable kernels (tinygp ``kernels.quasisep``).
_KERNELS = ("matern32", "matern52", "exp", "sho")


def _kernel_priors(kernel):
    from .priors import Normal

    # Weakly-informative, MB21333-style: the clean scale/location invariance
    # argument that governs the flux priors does not apply to GP hypers
    # (design note section 11), so a broad Normal in log-space is deliberate.
    priors = {
        "gp_log_amp": Normal(math.log(0.05), 1.5),
        "gp_log_scale": Normal(math.log(5.0), 1.5),
    }
    if kernel == "sho":
        priors["gp_log_quality"] = Normal(math.log(1.0 / math.sqrt(2.0)), 0.7)
    return priors


class _ResidualGPTerm:
    """HMC term: common-latent residual GP over all photometric datasets."""

    hmc_compatible = True

    def __init__(
        self,
        data,
        *,
        curves,
        reference,
        noise,
        kernel="matern32",
        common_latent=True,
        source_magnified=True,
        jitter=0.0,
    ):
        kernel = str(kernel).lower().replace("-", "").replace("_", "")
        if kernel not in _KERNELS:
            raise ValueError(
                "gp kernel must be one of " + ", ".join(_KERNELS) + f"; got {kernel!r}"
            )
        if not common_latent:
            raise NotImplementedError(
                "only the common-latent residual GP is implemented; "
                "per-dataset GPs are a later slice"
            )
        jitter = float(jitter)
        if not math.isfinite(jitter) or jitter < 0.0:
            raise ValueError("gp jitter must be finite and non-negative")

        # Compose the joint Gaussian likelihood purely for its shared machinery
        # (curve selection, profile-solve initialization, mean prediction).
        # Its own log_density is never evaluated -- this term supplies the GP.
        self._mean_model = LightCurveLikelihood(
            data,
            likelihood="gaussian",
            reference=reference,
            _noise=noise,
            curves=curves,
        )
        self._terms = self._mean_model._terms
        self.data = self._mean_model.data
        self.reference = self._mean_model.reference
        self.noise = noise
        self.kernel = kernel
        self.source_magnified = bool(source_magnified)
        self.jitter = jitter

        times = np.concatenate(
            [np.asarray(dataset.time, dtype=float) for dataset in self.data]
        )
        if not np.all(np.isfinite(times)):
            raise ValueError("photometric epochs must be finite for the residual GP")
        self._order = np.argsort(times, kind="stable")
        span = float(np.ptp(times)) if times.size else 0.0
        gaps = np.diff(np.sort(times))
        cadence = float(np.median(gaps)) if gaps.size else 1.0
        self._scale_bounds = (
            max(cadence, 1e-6),
            max(span, cadence * 2.0, 1e-3),
        )

    # -- parameter wiring ------------------------------------------------------

    @property
    def hyper_names(self):
        names = ("gp_log_amp", "gp_log_scale")
        if self.kernel == "sho":
            names = names + ("gp_log_quality",)
        return names

    def hyper_priors(self):
        return {name: prior for name, prior in _kernel_priors(self.kernel).items()}

    @property
    def required_parameters(self):
        return self._mean_model.required_parameters + self.hyper_names

    def suggest_initial_values(self, values):
        suggestions = dict(self._mean_model.suggest_initial_values(values))
        lo, hi = self._scale_bounds
        suggestions.setdefault("gp_log_scale", math.log(math.sqrt(lo * hi)))
        return suggestions

    # -- diagnostics --------------------------------------------------------------

    @property
    def selected_engines(self):
        return self._mean_model.selected_engines

    def diagnostics(self, *, reset=False):
        info = self._mean_model.diagnostics(reset=reset)
        info.update(
            {
                "likelihood": "gp",
                "gp_kernel": self.kernel,
                "gp_common_latent": True,
                "gp_source_magnified": self.source_magnified,
                "gp_jitter": self.jitter,
            }
        )
        return info

    def predictions(self, values):
        return self._mean_model.predictions(values)

    # -- likelihood -------------------------------------------------------------

    def _build_kernel(self, values):
        import jax.numpy as jnp
        from tinygp.kernels import quasisep as q

        amp = jnp.exp(values["gp_log_amp"])
        scale = jnp.exp(values["gp_log_scale"])
        if self.kernel == "matern32":
            return q.Matern32(scale=scale, sigma=amp)
        if self.kernel == "matern52":
            return q.Matern52(scale=scale, sigma=amp)
        if self.kernel == "exp":
            return q.Exp(scale=scale, sigma=amp)
        quality = jnp.exp(values["gp_log_quality"])
        omega = 2.0 * jnp.pi / scale
        return q.SHO(omega=omega, quality=quality, sigma=amp)

    def log_density(self, values):
        import jax.numpy as jnp
        from tinygp import GaussianProcess, solvers

        residuals = []
        whites = []
        times = []
        flux_logdet = jnp.asarray(0.0, dtype=jnp.float64)
        for term in self._terms:
            prediction, observed, error = self._mean_model._prediction(term, values)
            magnification = prediction.magnification
            source = prediction.source_flux
            loading = source * magnification if self.source_magnified else source
            loading = loading * jnp.ones_like(observed)
            loading = jnp.where(jnp.abs(loading) > 1e-12, loading, 1e-12)
            residuals.append((observed - prediction.flux) / loading)
            whites.append(error / loading)
            times.append(jnp.asarray(term.data.time, dtype=jnp.float64))
            flux_logdet = flux_logdet + jnp.sum(jnp.log(jnp.abs(loading)))

        order = self._order
        all_time = jnp.concatenate(times)[order]
        all_residual = jnp.concatenate(residuals)[order]
        all_white = jnp.concatenate(whites)[order]

        gp = GaussianProcess(
            self._build_kernel(values),
            all_time,
            diag=all_white**2 + self.jitter,
            solver=solvers.QuasisepSolver,
            mean=0.0,
            assume_sorted=True,
        )
        return gp.log_probability(all_residual) - flux_logdet


__all__ = ["_ResidualGPTerm"]
