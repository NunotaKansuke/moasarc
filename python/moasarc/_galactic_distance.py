"""Map sampler coordinates into the existing Galactic distance support."""

import math

import numpy as np


class GalacticDistanceBlock:
    def __init__(self, support, parameters, fixed):
        self.relation, bounds = support
        self.fixed = fixed
        prior_by_name = {parameter.name: parameter.prior for parameter in parameters}
        candidates = ("DS", "DL") if self.relation == "ordered" else ("DS",)
        dependencies = (
            {"DS"} if self.relation == "ordered"
            else {"theta_star", "rho", "piEN", "piEE"}
        )
        available = dependencies.issubset(prior_by_name.keys() | fixed.keys())
        self.names = tuple(name for name in candidates if available and name in prior_by_name)
        self.coordinate_names = tuple(f"z_galactic_{name}" for name in self.names)
        self.dimension = len(self.names)
        self.bounds = dict(bounds)
        for name in self.names:
            lo, hi = self.bounds[name]
            prior_lo, prior_hi = prior_by_name[name].bounds()
            self.bounds[name] = (max(lo, prior_lo), min(hi, prior_hi))
            if self.bounds[name][0] >= self.bounds[name][1]:
                raise ValueError(f"{name} prior and Galactic distance table have disjoint support")

    def _interval(self, name, values, xp):
        lo, hi = self.bounds[name]
        if name == "DL":
            return lo, xp.minimum(hi, values["DS"])
        dl_min, dl_max = self.bounds["DL"]
        if self.relation == "ordered":
            return xp.maximum(lo, self.fixed.get("DL", dl_min)), hi

        squared = values["piEN"] ** 2 + values["piEE"] ** 2
        positive = squared > 0
        pi_e = xp.where(positive, xp.sqrt(xp.where(positive, squared, 1.0)), 0.0)
        relative = (values["theta_star"] / values["rho"]) * pi_e
        near_denom = 1.0 - dl_min * relative
        far_denom = 1.0 - dl_max * relative
        # Invert DL = DS / (1 + pi_rel * DS). An unreachable upper
        # DL bound imposes no upper DS bound. An unreachable lower one
        # leaves this conditional slice of the target empty.
        near = dl_min / xp.where(near_denom > 0, near_denom, 1.0)
        far = dl_max / xp.where(far_denom > 0, far_denom, 1.0)
        lo = xp.maximum(lo, xp.where(near_denom > 0, near, hi))
        hi = xp.minimum(hi, xp.where(far_denom > 0, far, hi))
        return lo, hi

    def decode(self, coordinates, values):
        import jax
        import jax.numpy as jnp

        context = {**values, **self.fixed}
        decoded = {}
        logdet = jnp.asarray(0.0, dtype=coordinates.dtype)
        for name, z in zip(self.names, coordinates):
            lo, hi = self._interval(name, context, jnp)
            valid = hi > lo
            span = jnp.where(valid, hi - lo, 1.0)
            midpoint = sum(self.bounds[name]) * 0.5
            value = jnp.where(valid, lo + span * jax.nn.sigmoid(z), midpoint)
            jacobian = jnp.log(span) + jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z)
            logdet = logdet + jnp.where(valid, jacobian, -jnp.inf)
            decoded[name] = context[name] = value
        return decoded, logdet

    def _validate(self, name, value, lo, hi):
        if not lo < value < hi:
            raise ValueError(f"initial {name} must lie inside Galactic distance support ({lo:g}, {hi:g}) kpc")

    def fill_initial(self, values, explicit):
        context = {**values, **self.fixed}
        for name in self.names:
            lo, hi = self._interval(name, context, np)
            value = context[name]
            if name not in explicit and not lo < value < hi:
                value = lo + 0.5 * (hi - lo)
            self._validate(name, value, lo, hi)
            values[name] = context[name] = value

    def encode(self, values):
        context = {**values, **self.fixed}
        encoded = []
        for name in self.names:
            lo, hi = self._interval(name, context, np)
            value = context[name]
            self._validate(name, value, lo, hi)
            encoded.append(math.log(value - lo) - math.log(hi - value))
        return np.asarray(encoded)

    def metadata(self):
        return {
            "kind": "galactic_distance",
            "relation": self.relation,
            "physical": list(self.names),
            "bounds_kpc": dict(self.bounds),
        }
