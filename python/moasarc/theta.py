"""Internal conditional angular-radius terms used by Bayesian models."""

from __future__ import annotations

from gapmoe.source_star import log_radius_density, relation_center_and_scatter


class _ThetaStarTerm:
    """Conditional log-radius density for one sampled ``theta_star``."""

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
        return relation_center_and_scatter(self.relation, self._source_flux(values))

    def log_density(self, values):
        import jax.numpy as jnp

        theta = values[self.name]
        safe_theta = jnp.where(theta > 0.0, theta, 1.0)
        source_flux = self._source_flux(values)
        log_theta = jnp.log(safe_theta)
        if hasattr(self.relation, "log_radius_density") and any(jnp.ndim(f) for f in source_flux.values()):
            # Marginal flux quadrature supplies one broadcast grid per dataset.
            # A stellar photometry callback evaluates one co-located set of fluxes.
            import jax

            nodes = jnp.broadcast_arrays(log_theta, *source_flux.values())
            flat_flux = {name: node.ravel() for name, node in zip(source_flux, nodes[1:])}
            density = jax.vmap(self.relation.log_radius_density)(nodes[0].ravel(), flat_flux)
            density = density.reshape(nodes[0].shape)
        else:
            density = log_radius_density(self.relation, log_theta, source_flux)
        valid = (theta > 0) & jnp.isfinite(theta) & jnp.isfinite(density)
        return jnp.where(valid, density, -jnp.inf)

    def suggest_initial_values(self, values):
        try:
            if hasattr(self.relation, "log_radius_density"):
                suggest = getattr(self.relation, "initial_log_radius", None)
                if suggest is None:
                    return {}
                centre = suggest(self._source_flux(values))
            else:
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
            "conditional": "log_radius_density" if hasattr(self.relation, "log_radius_density") else "log_normal",
        }


def resolve_theta_star_relation(relation):
    if relation is None:
        raise TypeError(
            "model.theta_star() requires a relation; use @model.theta_star "
            "or pass relation=<callable>"
        )
    if not callable(relation) and not hasattr(relation, "log_center_and_sigma") and not callable(getattr(relation, "log_radius_density", None)):
        raise TypeError(
            "theta-star relation must be callable or implement "
            "log_center_and_sigma(source_flux) or log_radius_density(log_theta_mas, source_flux)"
        )
    return relation


__all__ = []
