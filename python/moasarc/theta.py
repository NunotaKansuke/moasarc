"""Internal conditional angular-radius terms used by Bayesian models."""

from __future__ import annotations

import inspect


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


class _ThetaStarTerm:
    """Conditional log-normal density for one sampled ``theta_star``."""

    hmc_compatible = True

    def __init__(self, relation, *, name, dataset_names):
        self.relation = relation
        self.name = str(name)
        self.dataset_names = tuple(dataset_names)
        self.required_parameters = (
            self.name,
            *(f"Fs_{dataset}" for dataset in self.dataset_names),
        )

    def _source_flux(self, values):
        return {
            dataset: values[f"Fs_{dataset}"] for dataset in self.dataset_names
        }

    def _centre_sigma(self, values):
        return _relation_callable(self.relation, self._source_flux(values))

    def log_density(self, values):
        import jax.numpy as jnp

        theta = values[self.name]
        centre, sigma = self._centre_sigma(values)
        safe_theta = jnp.where(theta > 0.0, theta, 1.0)
        safe_sigma = jnp.where(sigma > 0.0, sigma, 1.0)
        safe_centre = jnp.where(jnp.isfinite(centre), centre, 0.0)
        log_theta = jnp.log(safe_theta)
        z = (log_theta - safe_centre) / safe_sigma
        # This term is the Normal density in log(theta_star).  BayesModel.theta_star
        # registers an internal LogFlat physical-space measure whose -log(theta)
        # exactly cancels the log-coordinate Jacobian.  Adding another
        # -log(theta) here would therefore count that measure twice.
        density = (
            -0.5 * z * z
            - jnp.log(safe_sigma)
            - 0.5 * jnp.log(2.0 * jnp.pi)
        )
        valid = (
            jnp.isfinite(theta)
            & (theta > 0.0)
            & jnp.isfinite(centre)
            & jnp.isfinite(sigma)
            & (sigma > 0.0)
        )
        return jnp.where(valid, density, -jnp.inf)

    def suggest_initial_values(self, values):
        try:
            centre, _sigma = self._centre_sigma(values)
            import numpy as np

            centre = float(centre)
            if np.isfinite(centre):
                return {self.name: float(np.exp(centre))}
        except (KeyError, TypeError, ValueError):
            pass
        return {}

    def metadata(self):
        relation_metadata = getattr(self.relation, "metadata", None)
        relation_metadata = (
            relation_metadata()
            if relation_metadata is not None
            else {"kind": "callable"}
        )
        return {
            "name": self.name,
            "source_fluxes": list(self.dataset_names),
            "relation": relation_metadata,
            "conditional": "log_normal",
        }


def resolve_theta_star_relation(relation):
    if relation is None:
        raise TypeError(
            "model.theta_star() requires a relation; use @model.theta_star "
            "or pass relation=<callable>"
        )
    if not callable(relation) and not hasattr(relation, "log_center_and_sigma"):
        raise TypeError(
            "theta-star relation must be callable or implement "
            "log_center_and_sigma(source_flux)"
        )
    return relation


__all__ = []
