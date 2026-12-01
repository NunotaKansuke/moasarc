"""Built-in HMC parameterizations.

Users describe physical parameters and priors.  moasarc owns the sampler
coordinates: scalar support transforms are selected from the prior and
coupled microlensing charts are selected by :class:`ParameterizationConfig`.
There is intentionally no public arbitrary-reparameterization callback.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .priors import Flat, LogFlat, LogUniform, Normal, Uniform


_PARALLAX_NAMES = ("piEN", "piEE")


@dataclass(frozen=True)
class ParameterizationConfig:
    """Small set of supported sampler-chart choices.

    ``parallax='auto'`` starts from a direct pilot and permits the NUTS runner
    to fit and select an ``lb_conditional`` chart when the pilot has a
    ring-like parallax posterior.  ``orbit`` is reserved for the built-in
    circular-LOM chart family; scalar parameters remain automatic.
    """

    parallax: str = "auto"
    orbit: str = "auto"
    conditional_harmonics: int = 5

    def __post_init__(self):
        if self.parallax not in {"auto", "direct", "lb_logpolar", "lb_conditional"}:
            raise ValueError(
                "parallax must be 'auto', 'direct', 'lb_logpolar', or "
                "'lb_conditional'"
            )
        if self.orbit not in {"auto", "linear", "q"}:
            raise ValueError("orbit must be 'auto', 'linear', or 'q'")
        if (
            isinstance(self.conditional_harmonics, bool)
            or int(self.conditional_harmonics) != self.conditional_harmonics
            or not 1 <= int(self.conditional_harmonics) <= 12
        ):
            raise ValueError("conditional_harmonics must be between 1 and 12")


@dataclass(frozen=True)
class ConditionalParallaxModel:
    """Event-local transport model for the Galactic parallax ring."""

    basis_lb_from_ne: np.ndarray
    cut: float
    mean_coefficients: np.ndarray
    log_scale_coefficients: np.ndarray
    harmonics: int

    def __post_init__(self):
        if (
            isinstance(self.harmonics, bool)
            or int(self.harmonics) != self.harmonics
            or int(self.harmonics) < 1
        ):
            raise ValueError("harmonics must be a positive integer")
        basis = np.asarray(self.basis_lb_from_ne, dtype=float)
        mean = np.asarray(self.mean_coefficients, dtype=float)
        scale = np.asarray(self.log_scale_coefficients, dtype=float)
        expected = 1 + 2 * int(self.harmonics)
        if basis.shape != (2, 2) or not np.all(np.isfinite(basis)):
            raise ValueError("basis_lb_from_ne must be a finite 2x2 matrix")
        if mean.shape != (expected,) or scale.shape != (expected,):
            raise ValueError("conditional Fourier coefficient shape mismatch")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
            raise ValueError("conditional Fourier coefficients must be finite")
        if not np.isfinite(self.cut):
            raise ValueError("conditional angular cut must be finite")
        object.__setattr__(self, "basis_lb_from_ne", basis)
        object.__setattr__(self, "mean_coefficients", mean)
        object.__setattr__(self, "log_scale_coefficients", scale)

    def metadata(self):
        return {
            "kind": "lb_conditional",
            "basis_lb_from_ne": self.basis_lb_from_ne.tolist(),
            "cut": float(self.cut),
            "harmonics": int(self.harmonics),
            "mean_coefficients": self.mean_coefficients.tolist(),
            "log_scale_coefficients": self.log_scale_coefficients.tolist(),
        }


class _Block:
    names: tuple[str, ...]
    coordinate_names: tuple[str, ...]

    @property
    def dimension(self):
        return len(self.coordinate_names)

    def decode(self, coordinates, values):
        raise NotImplementedError

    def encode(self, values: Mapping[str, float]):
        raise NotImplementedError

    def metadata(self):
        return {"kind": type(self).__name__, "physical": list(self.names)}


class _IdentityBlock(_Block):
    def __init__(self, name):
        self.names = (name,)
        self.coordinate_names = (f"z_{name}",)

    def decode(self, coordinates, values):
        import jax.numpy as jnp

        return {self.names[0]: coordinates[0]}, jnp.asarray(0.0)

    def encode(self, values):
        value = float(values[self.names[0]])
        if not math.isfinite(value):
            raise ValueError(f"initial {self.names[0]} must be finite")
        return np.asarray([value])


class _AffineBlock(_Block):
    def __init__(self, name, center, scale):
        self.names = (name,)
        self.coordinate_names = (f"z_{name}",)
        self.center = float(center)
        self.scale = float(scale)

    def decode(self, coordinates, values):
        import jax.numpy as jnp

        value = self.center + self.scale * coordinates[0]
        return {self.names[0]: value}, jnp.log(abs(self.scale))

    def encode(self, values):
        value = float(values[self.names[0]])
        if not math.isfinite(value):
            raise ValueError(f"initial {self.names[0]} must be finite")
        return np.asarray([(value - self.center) / self.scale])

    def metadata(self):
        result = super().metadata()
        result.update(center=self.center, scale=self.scale)
        return result


class _LogBlock(_Block):
    def __init__(self, name, center=0.0, scale=1.0):
        self.names = (name,)
        self.coordinate_names = (f"z_log_{name}",)
        self.center = float(center)
        self.scale = float(scale)

    def decode(self, coordinates, values):
        import jax.numpy as jnp

        log_value = self.center + self.scale * coordinates[0]
        value = jnp.exp(log_value)
        return {self.names[0]: value}, log_value + jnp.log(abs(self.scale))

    def encode(self, values):
        value = float(values[self.names[0]])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"initial {self.names[0]} must be finite and positive")
        return np.asarray([(math.log(value) - self.center) / self.scale])

    def metadata(self):
        result = super().metadata()
        result.update(center=self.center, scale=self.scale)
        return result


class _SourceFluxRatioBlock(_Block):
    """Positive source fluxes represented by a reference and log ratios."""

    def __init__(self, names, reference_name, initial):
        self.names = tuple(names)
        if reference_name not in self.names:
            raise ValueError(
                f"reference source flux {reference_name!r} is not declared"
            )
        self.reference_name = reference_name
        self.other_names = tuple(
            name for name in self.names if name != reference_name
        )
        reference = float(initial[reference_name])
        if not math.isfinite(reference) or reference <= 0.0:
            raise ValueError(
                f"initial {reference_name} must be finite and positive"
            )
        self.log_reference_center = math.log(reference)
        invalid = [
            name
            for name in self.other_names
            if not math.isfinite(float(initial[name])) or float(initial[name]) <= 0.0
        ]
        if invalid:
            raise ValueError(
                "initial source fluxes must be finite and positive: "
                + ", ".join(invalid)
            )
        self.log_ratio_centers = {
            name: math.log(float(initial[name]) / reference)
            for name in self.other_names
        }
        self.coordinate_names = (
            f"z_log_{reference_name}",
            *(
                f"z_log_ratio_{name}_to_{reference_name}"
                for name in self.other_names
            ),
        )

    def decode(self, coordinates, values):
        import jax.numpy as jnp

        log_reference = self.log_reference_center + coordinates[0]
        values = {self.reference_name: jnp.exp(log_reference)}
        log_values = [log_reference]
        for index, name in enumerate(self.other_names, start=1):
            log_value = (
                log_reference + self.log_ratio_centers[name] + coordinates[index]
            )
            values[name] = jnp.exp(log_value)
            log_values.append(log_value)
        # det d(Fs_0, ..., Fs_n)/d(log Fs_0, log ratios) = product Fs_i.
        return values, jnp.sum(jnp.stack(log_values))

    def encode(self, values):
        reference = float(values[self.reference_name])
        if not math.isfinite(reference) or reference <= 0.0:
            raise ValueError(
                f"{self.reference_name} must be finite and positive"
            )
        log_reference = math.log(reference)
        coordinates = [log_reference - self.log_reference_center]
        for name in self.other_names:
            value = float(values[name])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            coordinates.append(
                math.log(value / reference) - self.log_ratio_centers[name]
            )
        return np.asarray(coordinates)

    def metadata(self):
        return {
            "kind": "source_flux_ratios",
            "physical": list(self.names),
            "reference": self.reference_name,
            "log_reference_center": self.log_reference_center,
            "log_ratio_centers": dict(self.log_ratio_centers),
        }


class _IntervalBlock(_Block):
    def __init__(self, name, lower, upper):
        self.names = (name,)
        self.coordinate_names = (f"z_bounded_{name}",)
        self.lower = float(lower)
        self.upper = float(upper)

    def decode(self, coordinates, values):
        import jax
        import jax.numpy as jnp

        z = coordinates[0]
        span = self.upper - self.lower
        probability = jax.nn.sigmoid(z)
        value = self.lower + span * probability
        logdet = (
            math.log(span)
            + jax.nn.log_sigmoid(z)
            + jax.nn.log_sigmoid(-z)
        )
        return {self.names[0]: value}, jnp.asarray(logdet)

    def encode(self, values):
        value = float(values[self.names[0]])
        if not math.isfinite(value) or not self.lower < value < self.upper:
            raise ValueError(
                f"initial {self.names[0]} must be finite and strictly inside "
                f"({self.lower}, {self.upper})"
            )
        probability = (value - self.lower) / (self.upper - self.lower)
        return np.asarray([math.log(probability) - math.log1p(-probability)])

    def metadata(self):
        result = super().metadata()
        result.update(lower=self.lower, upper=self.upper)
        return result


class _LogIntervalBlock(_Block):
    def __init__(self, name, lower, upper):
        self.names = (name,)
        self.coordinate_names = (f"z_log_bounded_{name}",)
        self.log_lower = math.log(float(lower))
        self.log_upper = math.log(float(upper))

    def decode(self, coordinates, values):
        import jax
        import jax.numpy as jnp

        z = coordinates[0]
        span = self.log_upper - self.log_lower
        probability = jax.nn.sigmoid(z)
        log_value = self.log_lower + span * probability
        value = jnp.exp(log_value)
        logdet = (
            log_value
            + math.log(span)
            + jax.nn.log_sigmoid(z)
            + jax.nn.log_sigmoid(-z)
        )
        return {self.names[0]: value}, logdet

    def encode(self, values):
        value = float(values[self.names[0]])
        lower = math.exp(self.log_lower)
        upper = math.exp(self.log_upper)
        if not math.isfinite(value) or not lower < value < upper:
            raise ValueError(
                f"initial {self.names[0]} must be finite and strictly inside "
                f"({lower}, {upper})"
            )
        probability = (math.log(value) - self.log_lower) / (
            self.log_upper - self.log_lower
        )
        return np.asarray([math.log(probability) - math.log1p(-probability)])

    def metadata(self):
        result = super().metadata()
        result.update(lower=math.exp(self.log_lower), upper=math.exp(self.log_upper))
        return result


class _LBLogPolarBlock(_Block):
    def __init__(self, basis_lb_from_ne, initial):
        basis = np.asarray(basis_lb_from_ne, dtype=float)
        if basis.shape != (2, 2) or not np.all(np.isfinite(basis)):
            raise ValueError("Galactic tangent basis must be a finite 2x2 matrix")
        self.names = _PARALLAX_NAMES
        self.coordinate_names = ("z_log_piE", "z_piE_phi_lb")
        self.basis = basis
        pi_lb = basis @ np.asarray(initial, dtype=float)
        radius = max(float(np.hypot(*pi_lb)), 1e-6)
        phi = float(np.arctan2(pi_lb[1], pi_lb[0]))
        self.eta_center = math.log(radius)
        # Put the chart seam opposite the fiducial angle.  A logistic angular
        # coordinate covers exactly one turn, avoiding the infinitely repeated
        # modes produced by the former unbounded ``radius * phi`` coordinate.
        self.angle_cut = phi - math.pi
        self.eta_scale = 0.5

    def decode(self, coordinates, values):
        import jax
        import jax.numpy as jnp

        eta = self.eta_center + self.eta_scale * coordinates[0]
        radius = jnp.exp(eta)
        angle_logit = coordinates[1]
        probability = jax.nn.sigmoid(angle_logit)
        phi = self.angle_cut + 2.0 * jnp.pi * probability
        pi_lb = radius * jnp.stack((jnp.cos(phi), jnp.sin(phi)))
        pi_ne = jnp.asarray(self.basis.T) @ pi_lb
        logdet = (
            2.0 * eta
            + math.log(abs(self.eta_scale))
            + math.log(2.0 * math.pi)
            + jax.nn.log_sigmoid(angle_logit)
            + jax.nn.log_sigmoid(-angle_logit)
        )
        return {"piEN": pi_ne[0], "piEE": pi_ne[1]}, logdet

    def encode(self, values):
        pi_lb = self.basis @ np.asarray(
            [values["piEN"], values["piEE"]], dtype=float
        )
        radius = float(np.hypot(*pi_lb))
        if radius <= 0.0:
            raise ValueError("lb_logpolar requires nonzero parallax")
        eta = math.log(radius)
        phi = math.atan2(pi_lb[1], pi_lb[0])
        fraction = float(np.remainder(phi - self.angle_cut, 2.0 * math.pi)) / (
            2.0 * math.pi
        )
        if not 0.0 < fraction < 1.0:
            raise ValueError("parallax lies on the lb_logpolar angular seam")
        angle_logit = math.log(fraction) - math.log1p(-fraction)
        return np.asarray([
            (eta - self.eta_center) / self.eta_scale,
            angle_logit,
        ])

    def metadata(self):
        result = super().metadata()
        result.update(
            kind="lb_logpolar",
            basis_lb_from_ne=self.basis.tolist(),
            eta_center=self.eta_center,
            angle_cut=self.angle_cut,
            eta_scale=self.eta_scale,
        )
        return result


def _fourier_jax(phi, coefficients, harmonics):
    import jax.numpy as jnp

    value = coefficients[0]
    for order in range(1, harmonics + 1):
        value = (
            value
            + coefficients[2 * order - 1] * jnp.cos(order * phi)
            + coefficients[2 * order] * jnp.sin(order * phi)
        )
    return value


def _fourier_numpy(phi, coefficients, harmonics):
    value = float(coefficients[0])
    for order in range(1, harmonics + 1):
        value += float(coefficients[2 * order - 1]) * math.cos(order * phi)
        value += float(coefficients[2 * order]) * math.sin(order * phi)
    return value


class _LBConditionalBlock(_Block):
    def __init__(self, model: ConditionalParallaxModel):
        self.names = _PARALLAX_NAMES
        self.coordinate_names = ("pi_conditional_z", "pi_phi_lb_logit")
        self.model = model

    def decode(self, coordinates, values):
        import jax
        import jax.numpy as jnp

        z_radius, angle_logit = coordinates
        probability = jax.nn.sigmoid(angle_logit)
        phi = self.model.cut + 2.0 * jnp.pi * probability
        mean_coeff = jnp.asarray(self.model.mean_coefficients)
        scale_coeff = jnp.asarray(self.model.log_scale_coefficients)
        center = _fourier_jax(phi, mean_coeff, self.model.harmonics)
        log_scale = _fourier_jax(phi, scale_coeff, self.model.harmonics)
        log_radius = center + jnp.exp(log_scale) * z_radius
        radius = jnp.exp(log_radius)
        pi_lb = radius * jnp.stack((jnp.cos(phi), jnp.sin(phi)))
        pi_ne = jnp.asarray(self.model.basis_lb_from_ne.T) @ pi_lb
        log_angle_jac = (
            jnp.log(2.0 * jnp.pi)
            + jax.nn.log_sigmoid(angle_logit)
            + jax.nn.log_sigmoid(-angle_logit)
        )
        logdet = 2.0 * log_radius + log_scale + log_angle_jac
        return {"piEN": pi_ne[0], "piEE": pi_ne[1]}, logdet

    def encode(self, values):
        pi_lb = self.model.basis_lb_from_ne @ np.asarray(
            [values["piEN"], values["piEE"]], dtype=float
        )
        radius = float(np.hypot(*pi_lb))
        if radius <= 0.0:
            raise ValueError("lb_conditional requires nonzero parallax")
        phi = math.atan2(pi_lb[1], pi_lb[0])
        fraction = float(np.remainder(phi - self.model.cut, 2.0 * np.pi)) / (
            2.0 * np.pi
        )
        fraction = float(np.clip(fraction, 1e-12, 1.0 - 1e-12))
        angle_logit = math.log(fraction) - math.log1p(-fraction)
        center = _fourier_numpy(
            phi, self.model.mean_coefficients, self.model.harmonics
        )
        log_scale = _fourier_numpy(
            phi, self.model.log_scale_coefficients, self.model.harmonics
        )
        z_radius = (math.log(radius) - center) / math.exp(log_scale)
        return np.asarray([z_radius, angle_logit])

    def metadata(self):
        return self.model.metadata()


_TE_HUB_NAME = "tE"
_TE_HUB_COMPANION_NAMES = ("u0", "rho", "q")


def _te_hub_companion_mode(prior, *, force_log=False):
    """Pick the coordinate family for a tE-hub companion from its own prior.

    Mirrors ``_scalar_block``'s dispatch: a log-domain prior (``LogFlat``,
    ``LogUniform``, or ``optimizer_transform == 'log'``) pairs with tE
    multiplicatively in log-space; anything else pairs linearly.  Bounded
    priors keep their own hard interval -- see ``_TEHubBlock`` -- so there is
    no hard cut regardless of tE.  ``force_log`` (set for an active galactic
    prior / GAPMOE, whose flow is defined over log(q), log(s), ...) only
    promotes an *unbounded* prior (``Flat``/``Normal``) to the log family; a
    bounded prior's declared box is never reinterpreted.
    """

    if isinstance(prior, LogFlat):
        return "log"
    if isinstance(prior, LogUniform):
        return "log_bounded"
    if isinstance(prior, Uniform):
        return "linear_bounded"
    if isinstance(prior, (Flat, Normal)):
        return "log" if force_log else "linear"
    lower, upper = map(float, prior.bounds())
    is_log = getattr(prior, "optimizer_transform", "identity") == "log"
    if math.isfinite(lower) and math.isfinite(upper):
        if is_log and lower <= 0.0:
            raise ValueError("log-domain prior has nonpositive bounds")
        return "log_bounded" if is_log else "linear_bounded"
    return "log" if (is_log or force_log) else "linear"


class _TEHubBlock(_Block):
    """Couples tE with its classically degenerate companions.

    Each companion X keeps exactly the prior the user declared -- only the
    *sampler coordinate* changes.  A companion pairs with the hub either
    multiplicatively in log-space (``log(tE * X)``, for positive/log-domain
    X such as rho, q, or a reference source flux) or linearly (``tE * X``,
    for signed/linear-domain X such as u0).  These are the classic Gould
    t_eff / t_star invariants: they are far better constrained by the data
    than tE and X separately, so fixing them as sampler coordinates removes
    most of the tE/u0/rho/q degeneracy before any Fisher whitening runs.

    Bounded (``Uniform``/``LogUniform``) companions keep their own hard
    interval exactly -- coupling only shifts *where inside that fixed
    interval* the coordinate lands as tE moves (a shear of the pre-sigmoid
    argument), so the physical value can never leave its declared bounds and
    there is no discontinuity ("hard cut") introduced by the coupling.

    See docs/core-design.md section 10 phase 2.
    """

    def __init__(self, hub_name, hub_initial, companions):
        # companions: sequence of (name, prior, initial, force_log).
        self.names = (hub_name,) + tuple(
            name for name, _prior, _initial, _force_log in companions
        )
        self._hub_name = hub_name
        hub_initial = float(hub_initial)
        if not math.isfinite(hub_initial) or hub_initial <= 0.0:
            raise ValueError(f"initial {hub_name} must be finite and positive")
        self._hub_center = math.log(hub_initial)
        coordinate_names = [f"z_hub_log_{hub_name}"]
        self._companions = []
        for name, prior, initial, force_log in companions:
            initial = float(initial)
            if not math.isfinite(initial):
                raise ValueError(f"initial {name} must be finite")
            mode = _te_hub_companion_mode(prior, force_log=force_log)
            entry = {"name": name, "mode": mode}
            if mode == "linear":
                entry["center"] = hub_initial * initial
                coordinate_names.append(f"z_hub_{name}")
            elif mode == "log":
                if initial <= 0.0:
                    raise ValueError(f"initial {name} must be positive")
                entry["center"] = self._hub_center + math.log(initial)
                coordinate_names.append(f"z_hub_log_{name}")
            else:
                lower, upper = map(float, prior.bounds())
                if mode == "log_bounded":
                    if lower <= 0.0:
                        raise ValueError(f"{name} log-domain bounds must be positive")
                    lower, upper = math.log(lower), math.log(upper)
                    if initial <= 0.0:
                        raise ValueError(f"initial {name} must be positive")
                    natural_initial = math.log(initial)
                else:
                    natural_initial = initial
                span = upper - lower
                if not lower < natural_initial < upper:
                    raise ValueError(
                        f"initial {name} must be strictly inside its declared bounds"
                    )
                probability = (natural_initial - lower) / span
                logit_initial = math.log(probability) - math.log1p(-probability)
                entry["lower"] = lower
                entry["span"] = span
                # Chosen so z=0 at the hub's own initial value reproduces the
                # companion's physical initial value exactly.
                entry["shift"] = logit_initial + self._hub_center
                coordinate_names.append(f"z_hub_bounded_{name}")
            self._companions.append(entry)
        self.coordinate_names = tuple(coordinate_names)

    def decode(self, coordinates, values):
        import jax
        import jax.numpy as jnp

        log_hub = self._hub_center + coordinates[0]
        hub_value = jnp.exp(log_hub)
        result = {self._hub_name: hub_value}
        logdet = log_hub
        for index, entry in enumerate(self._companions, start=1):
            z = coordinates[index]
            mode = entry["mode"]
            if mode == "linear":
                combo = entry["center"] + z
                value = combo / hub_value
                logdet = logdet - log_hub
            elif mode == "log":
                combo = entry["center"] + z
                value = jnp.exp(combo - log_hub)
                logdet = logdet + (combo - log_hub)
            else:
                argument = z - log_hub + entry["shift"]
                probability = jax.nn.sigmoid(argument)
                natural = entry["lower"] + entry["span"] * probability
                term = (
                    math.log(entry["span"])
                    + jax.nn.log_sigmoid(argument)
                    + jax.nn.log_sigmoid(-argument)
                )
                if mode == "log_bounded":
                    value = jnp.exp(natural)
                    logdet = logdet + natural + term
                else:
                    value = natural
                    logdet = logdet + term
            result[entry["name"]] = value
        return result, logdet

    def encode(self, values):
        hub_value = float(values[self._hub_name])
        if not math.isfinite(hub_value) or hub_value <= 0.0:
            raise ValueError(f"{self._hub_name} must be finite and positive")
        log_hub = math.log(hub_value)
        coordinates = [log_hub - self._hub_center]
        for entry in self._companions:
            name = entry["name"]
            value = float(values[name])
            mode = entry["mode"]
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if mode == "linear":
                coordinates.append(hub_value * value - entry["center"])
            elif mode == "log":
                if value <= 0.0:
                    raise ValueError(f"{name} must be positive")
                coordinates.append((log_hub + math.log(value)) - entry["center"])
            else:
                natural = math.log(value) if mode == "log_bounded" else value
                lower, span = entry["lower"], entry["span"]
                if not lower < natural < lower + span:
                    raise ValueError(
                        f"{name} must be strictly inside its declared bounds"
                    )
                probability = (natural - lower) / span
                logit = math.log(probability) - math.log1p(-probability)
                coordinates.append(logit + log_hub - entry["shift"])
        return np.asarray(coordinates)

    def metadata(self):
        return {
            "kind": "te_hub",
            "physical": list(self.names),
            "hub": self._hub_name,
            "companions": [dict(entry) for entry in self._companions],
        }


class _HubFluxRatioBlock(_Block):
    """Log-ratio coordinates for source fluxes whose reference is produced
    by a tE-hub companion elsewhere in the plan (see ``_TEHubBlock``)."""

    def __init__(self, other_names, reference_name, initial):
        self.names = tuple(other_names)
        self.reference_name = reference_name
        reference = float(initial[reference_name])
        if not math.isfinite(reference) or reference <= 0.0:
            raise ValueError(f"initial {reference_name} must be finite and positive")
        invalid = [
            name
            for name in self.names
            if not math.isfinite(float(initial[name])) or float(initial[name]) <= 0.0
        ]
        if invalid:
            raise ValueError(
                "initial source fluxes must be finite and positive: "
                + ", ".join(invalid)
            )
        self.log_ratio_centers = {
            name: math.log(float(initial[name]) / reference) for name in self.names
        }
        self.coordinate_names = tuple(
            f"z_log_ratio_{name}_to_{reference_name}" for name in self.names
        )

    def decode(self, coordinates, values):
        import jax.numpy as jnp

        log_reference = jnp.log(values[self.reference_name])
        result = {}
        log_values = []
        for index, name in enumerate(self.names):
            log_value = (
                log_reference + self.log_ratio_centers[name] + coordinates[index]
            )
            result[name] = jnp.exp(log_value)
            log_values.append(log_value)
        if not log_values:
            return result, jnp.asarray(0.0)
        return result, jnp.sum(jnp.stack(log_values))

    def encode(self, values):
        reference = float(values[self.reference_name])
        if not math.isfinite(reference) or reference <= 0.0:
            raise ValueError(f"{self.reference_name} must be finite and positive")
        coordinates = []
        for name in self.names:
            value = float(values[name])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            coordinates.append(
                math.log(value / reference) - self.log_ratio_centers[name]
            )
        return np.asarray(coordinates)

    def metadata(self):
        return {
            "kind": "hub_source_flux_ratios",
            "physical": list(self.names),
            "reference": self.reference_name,
            "log_ratio_centers": dict(self.log_ratio_centers),
        }


class ParameterizationPlan:
    """Concrete built-in mapping from sampler coordinates to physical values."""

    def __init__(self, parameters, blocks, initial_values, config, whitening=None):
        self.parameters = tuple(parameters)
        self.blocks = tuple(blocks)
        self.config = config
        self._initial_values = dict(initial_values)
        self.whitening = _validate_whitening(
            whitening,
            sum(block.dimension for block in self.blocks),
        )
        self.coordinate_names = tuple(
            name for block in self.blocks for name in block.coordinate_names
        )
        self.physical_names = tuple(parameter.name for parameter in self.parameters)
        if len(self.coordinate_names) != len(self.physical_names):
            raise RuntimeError("parameterization changed target dimension")

    @property
    def dimension(self):
        return len(self.coordinate_names)

    def decode(self, position):
        import jax.numpy as jnp

        position = jnp.asarray(position)
        if position.shape != (self.dimension,):
            raise ValueError(
                f"sampler position has shape {position.shape}; expected "
                f"({self.dimension},)"
            )
        values = {}
        logdet = jnp.asarray(0.0, dtype=position.dtype)
        if self.whitening is not None:
            centre, lower = self.whitening
            centre = jnp.asarray(centre, dtype=position.dtype)
            lower = jnp.asarray(lower, dtype=position.dtype)
            position = centre + lower @ position
            # lower is lower-triangular: log|det| is the sum of log|diagonal|.
            logdet = logdet + jnp.sum(jnp.log(jnp.abs(jnp.diagonal(lower))))
        cursor = 0
        for block in self.blocks:
            decoded, block_logdet = block.decode(
                position[cursor:cursor + block.dimension], values
            )
            values.update(decoded)
            logdet = logdet + block_logdet
            cursor += block.dimension
        return values, logdet

    def encode(self, values: Mapping[str, float]):
        merged = dict(self._initial_values)
        merged.update(values)
        raw = np.concatenate([block.encode(merged) for block in self.blocks])
        if self.whitening is None:
            return raw
        centre, lower = self.whitening
        # Solve lower @ w = raw - centre for the whitened coordinate.
        return np.linalg.solve(np.asarray(lower), raw - np.asarray(centre))

    def with_whitening(self, whitening):
        """Return an equivalent plan carrying a linear coordinate pre-transform."""

        return ParameterizationPlan(
            self.parameters,
            self.blocks,
            self._initial_values,
            self.config,
            whitening=whitening,
        )

    @property
    def initial_position(self):
        return self.encode({})

    def metadata(self):
        return {
            "coordinate_names": list(self.coordinate_names),
            "physical_names": list(self.physical_names),
            "parallax": self.config.parallax,
            "orbit": self.config.orbit,
            "blocks": [block.metadata() for block in self.blocks],
            "whitening": (
                None
                if self.whitening is None
                else {
                    "centre": np.asarray(self.whitening[0]).tolist(),
                    "lower": np.asarray(self.whitening[1]).tolist(),
                }
            ),
        }


def _prior_initial(prior):
    if isinstance(prior, Normal):
        return prior.mean
    if isinstance(prior, LogUniform):
        return math.sqrt(prior.lower * prior.upper)
    if isinstance(prior, Uniform):
        return 0.5 * (prior.lower + prior.upper)
    if isinstance(prior, LogFlat):
        return 1.0
    if isinstance(prior, Flat):
        return 0.0
    initial = getattr(prior, "initial", None)
    if initial is not None:
        return float(initial() if callable(initial) else initial)
    lower, upper = map(float, prior.bounds())
    if math.isfinite(lower) and math.isfinite(upper):
        if getattr(prior, "optimizer_transform", "identity") == "log":
            return math.sqrt(lower * upper)
        return 0.5 * (lower + upper)
    if lower > 0.0:
        return max(1.0, lower * 2.0)
    return 0.0


def _scalar_block(parameter, *, force_log=False):
    prior = parameter.prior
    name = parameter.name
    if isinstance(prior, Normal):
        return _LogBlock(name) if force_log else _AffineBlock(name, prior.mean, prior.sigma)
    if isinstance(prior, LogUniform):
        return _LogIntervalBlock(name, prior.lower, prior.upper)
    if isinstance(prior, Uniform):
        return _IntervalBlock(name, prior.lower, prior.upper)
    if isinstance(prior, LogFlat):
        return _LogBlock(name)
    if isinstance(prior, Flat):
        return _LogBlock(name) if force_log else _IdentityBlock(name)

    lower, upper = map(float, prior.bounds())
    is_log = getattr(prior, "optimizer_transform", "identity") == "log"
    if math.isfinite(lower) and math.isfinite(upper):
        if is_log:
            if lower <= 0.0:
                raise ValueError(f"log-domain prior for {name!r} has nonpositive bounds")
            return _LogIntervalBlock(name, lower, upper)
        return _IntervalBlock(name, lower, upper)
    if is_log or force_log:
        return _LogBlock(name)
    return _IdentityBlock(name)


def build_parameterization(
    parameters: Sequence[Any],
    *,
    config: ParameterizationConfig,
    sky=None,
    conditional_model: ConditionalParallaxModel | None = None,
    initial_values: Mapping[str, float] | None = None,
    source_flux_chart: Mapping[str, Any] | None = None,
    whitening=None,
    has_galactic_prior=False,
):
    """Build the concrete plan selected by moasarc's supported options."""

    parameters = tuple(parameters)
    if config.orbit == "q":
        raise NotImplementedError(
            "the built-in circular-LOM q chart is the next migration slice; "
            "use orbit='auto' or 'linear' for the current HMC core"
        )
    names = [parameter.name for parameter in parameters]
    parameter_by_name = {parameter.name: parameter for parameter in parameters}
    initial = {parameter.name: _prior_initial(parameter.prior) for parameter in parameters}
    if initial_values:
        initial.update({name: float(value) for name, value in initial_values.items()})

    parallax = config.parallax
    if parallax == "auto":
        parallax = "lb_conditional" if conditional_model is not None else "direct"
    if parallax != "direct" and not all(name in names for name in _PARALLAX_NAMES):
        raise ValueError(f"parallax chart {parallax!r} requires piEN and piEE parameters")

    basis = None
    if parallax in {"lb_logpolar", "lb_conditional"}:
        if conditional_model is not None:
            basis = conditional_model.basis_lb_from_ne
        elif sky is not None:
            basis = galactic_tangent_basis(sky.ra_deg, sky.dec_deg)
        else:
            raise ValueError(f"parallax chart {parallax!r} requires Event.sky")

    blocks = []
    skipped = set()
    source_flux_names = ()
    source_flux_reference = None
    if source_flux_chart is not None:
        source_flux_names = tuple(source_flux_chart["names"])
        source_flux_reference = str(source_flux_chart["reference"])
        missing = [name for name in source_flux_names if name not in names]
        if missing:
            raise ValueError(
                "source-flux chart requires sampled parameters: "
                + ", ".join(missing)
            )
        for name in source_flux_names:
            lower, upper = map(float, parameter_by_name[name].prior.bounds())
            if lower < 0.0 or math.isfinite(upper):
                raise ValueError(
                    f"source flux {name!r} needs a positive, unbounded prior "
                    "for the reference-ratio HMC chart; use moasarc.dist.LogFlat()"
                )
            if getattr(
                parameter_by_name[name].prior, "optimizer_transform", "identity"
            ) != "log":
                raise ValueError(
                    f"source flux {name!r} must use a log-domain prior"
                )

    # Mandatory tE-hub: whenever tE and at least one of its classically
    # degenerate companions (u0, rho, q) are sampled, replace their
    # independent coordinates with the tE-invariant combinations (t_eff =
    # tE*u0, tE*rho, tE*q, ...).  When a joint source-flux chart is also
    # present, its reference coordinate is folded in too (log(tE*Fs_ref));
    # the other datasets' log-ratio coordinates are untouched.  See
    # docs/core-design.md section 10 phase 2.
    hub_companion_names = tuple(
        name for name in _TE_HUB_COMPANION_NAMES if name in names
    )
    hub_active = _TE_HUB_NAME in names and bool(hub_companion_names)
    hub_names = {_TE_HUB_NAME, *hub_companion_names} if hub_active else set()
    hub_flux_reference = (
        source_flux_reference if hub_active and source_flux_chart is not None else None
    )
    hub_group = hub_names | (set(source_flux_names) if hub_flux_reference else set())

    for parameter in parameters:
        if parameter.name in skipped:
            continue
        if hub_active and parameter.name in hub_group:
            companions = [
                (
                    name,
                    parameter_by_name[name].prior,
                    initial[name],
                    has_galactic_prior and name in ("rho", "q"),
                )
                for name in hub_companion_names
            ]
            if hub_flux_reference is not None:
                companions.append(
                    (
                        hub_flux_reference,
                        parameter_by_name[hub_flux_reference].prior,
                        initial[hub_flux_reference],
                        True,
                    )
                )
            blocks.append(
                _TEHubBlock(_TE_HUB_NAME, initial[_TE_HUB_NAME], companions)
            )
            skipped.update(hub_names)
            if hub_flux_reference is not None:
                skipped.update(source_flux_names)
                other = tuple(
                    name for name in source_flux_names if name != hub_flux_reference
                )
                if other:
                    blocks.append(
                        _HubFluxRatioBlock(other, hub_flux_reference, initial)
                    )
            continue
        if parameter.name in source_flux_names:
            blocks.append(
                _SourceFluxRatioBlock(
                    source_flux_names, source_flux_reference, initial
                )
            )
            skipped.update(source_flux_names)
            continue
        if parameter.name == "piEN" and parallax != "direct":
            if parallax == "lb_logpolar":
                block = _LBLogPolarBlock(
                    basis, [initial["piEN"], initial["piEE"]]
                )
            else:
                if conditional_model is None:
                    raise ValueError(
                        "lb_conditional requires a fitted conditional parallax model"
                    )
                block = _LBConditionalBlock(conditional_model)
            blocks.append(block)
            skipped.add("piEE")
            continue
        blocks.append(_scalar_block(parameter))

    concrete = ParameterizationConfig(
        parallax=parallax,
        orbit=config.orbit,
        conditional_harmonics=config.conditional_harmonics,
    )
    return ParameterizationPlan(
        parameters, blocks, initial, concrete, whitening=whitening
    )


def _validate_whitening(whitening, dimension):
    if whitening is None:
        return None
    centre, lower = whitening
    centre = np.asarray(centre, dtype=float)
    lower = np.asarray(lower, dtype=float)
    if centre.shape != (dimension,):
        raise ValueError(
            f"whitening centre has shape {centre.shape}; expected ({dimension},)"
        )
    if lower.shape != (dimension, dimension):
        raise ValueError(
            f"whitening matrix has shape {lower.shape}; expected "
            f"({dimension}, {dimension})"
        )
    if not np.all(np.isfinite(centre)) or not np.all(np.isfinite(lower)):
        raise ValueError("whitening transform must be finite")
    diagonal = np.diagonal(lower)
    if np.any(np.abs(diagonal) < 1e-300) or not np.allclose(
        lower, np.tril(lower), atol=0.0
    ):
        raise ValueError("whitening matrix must be lower-triangular and invertible")
    return (centre, lower)


def compute_fisher_transform(
    target,
    position=None,
    *,
    eigenvalue_floor_rel=1e-8,
    eigenvalue_floor_abs=1e-8,
):
    """Whiten sampler coordinates with the local Fisher metric.

    Mirrors MB21333's ``compute_fisher_transform``: form the metric
    ``M = d^2(-log p)/dz^2`` at ``position`` (autodiff Hessian of the compiled
    target -- never a finite-difference full Hessian, which OOM'd in PB24160),
    project it onto the PSD cone with an eigenvalue floor, and return
    ``(centre, lower)`` with ``lower = chol(M^{-1})`` so that the substitution
    ``z = centre + lower @ w`` makes the Hessian in ``w`` approximately the
    identity.  Feed the result back through ``plan.with_whitening`` /
    ``compile(whitening=...)``.
    """

    import jax
    import jax.numpy as jnp

    if position is None:
        position = target.initial_position
    position = jnp.asarray(np.asarray(position, dtype=float))

    hessian = jax.hessian(lambda z: -target.log_density(z))(position)
    metric = 0.5 * (hessian + hessian.T)
    metric = np.asarray(metric, dtype=float)
    if not np.all(np.isfinite(metric)):
        raise ValueError("Fisher metric is non-finite at the requested position")

    eigenvalues, vectors = np.linalg.eigh(metric)
    floor = max(
        eigenvalue_floor_abs,
        eigenvalue_floor_rel * float(np.max(np.abs(eigenvalues))),
    )
    clipped = np.clip(eigenvalues, floor, None)
    # M^{-1} = V diag(1/lambda) V^T; its Cholesky is V diag(1/sqrt(lambda)) Q
    # for any orthogonal Q, so take the lower-triangular factor directly.
    inverse = (vectors / clipped) @ vectors.T
    inverse = 0.5 * (inverse + inverse.T)
    lower = np.linalg.cholesky(inverse)
    centre = np.asarray(position, dtype=float)
    return (centre, lower)


def _fourier_design(phi, harmonics):
    columns = [np.ones_like(phi)]
    for order in range(1, harmonics + 1):
        columns.extend((np.cos(order * phi), np.sin(order * phi)))
    return np.column_stack(columns)


def fit_conditional_parallax(
    pi_en,
    pi_ee,
    *,
    basis_lb_from_ne,
    harmonics=5,
):
    """Fit the event-local ``m(phi), s(phi)`` transport from pilot draws."""

    basis = np.asarray(basis_lb_from_ne, dtype=float)
    ne = np.column_stack((np.ravel(pi_en), np.ravel(pi_ee)))
    lb = ne @ basis.T
    radius = np.hypot(lb[:, 0], lb[:, 1])
    valid = np.all(np.isfinite(lb), axis=1) & np.isfinite(radius) & (radius > 0.0)
    if np.count_nonzero(valid) < max(100, 12 * (1 + 2 * harmonics)):
        raise ValueError("too few finite parallax pilot draws for conditional fit")
    lb = lb[valid]
    radius = radius[valid]
    phi = np.mod(np.arctan2(lb[:, 1], lb[:, 0]), 2.0 * np.pi)
    log_radius = np.log(radius)

    histogram, edges = np.histogram(phi, bins=max(36, 8 * harmonics))
    cut_index = int(np.argmin(histogram))
    cut = float(0.5 * (edges[cut_index] + edges[cut_index + 1]))

    design = _fourier_design(phi, harmonics)
    mean_coefficients, *_ = np.linalg.lstsq(design, log_radius, rcond=None)
    residual = log_radius - design @ mean_coefficients

    n_bins = max(24, 6 * harmonics)
    bin_edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    global_scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.05)
    scales = np.full(n_bins, global_scale)
    for index in range(n_bins):
        selected = (phi >= bin_edges[index]) & (phi < bin_edges[index + 1])
        if np.count_nonzero(selected) >= 8:
            local = residual[selected]
            robust = 1.4826 * np.median(np.abs(local - np.median(local)))
            if np.isfinite(robust) and robust > 1e-3:
                scales[index] = robust
    scales = np.clip(scales, 0.02, max(2.0, 5.0 * global_scale))
    scale_design = _fourier_design(centers, harmonics)
    log_scale_coefficients, *_ = np.linalg.lstsq(
        scale_design, np.log(scales), rcond=None
    )
    return ConditionalParallaxModel(
        basis_lb_from_ne=basis,
        cut=cut,
        mean_coefficients=mean_coefficients,
        log_scale_coefficients=log_scale_coefficients,
        harmonics=int(harmonics),
    )


def parallax_is_ring_like(pi_en, pi_ee):
    """Conservative pilot diagnostic used by ``parallax='auto'``."""

    radius = np.hypot(np.ravel(pi_en), np.ravel(pi_ee))
    radius = radius[np.isfinite(radius)]
    if radius.size < 100:
        return False
    median = float(np.median(radius))
    if median <= 0.0 or float(np.quantile(radius, 0.05)) <= 0.08 * median:
        return False
    angle = np.mod(np.arctan2(np.ravel(pi_ee), np.ravel(pi_en)), 2.0 * np.pi)
    angle = angle[np.isfinite(angle)]
    occupied, _ = np.histogram(angle, bins=16)
    return np.count_nonzero(occupied) >= 8


def galactic_tangent_basis(ra_deg, dec_deg):
    """Return rows mapping ICRS north/east tangent vectors to Galactic l/b."""

    ra = math.radians(float(ra_deg))
    dec = math.radians(float(dec_deg))
    direction = np.asarray([
        math.cos(dec) * math.cos(ra),
        math.cos(dec) * math.sin(ra),
        math.sin(dec),
    ])
    north = np.asarray([
        -math.sin(dec) * math.cos(ra),
        -math.sin(dec) * math.sin(ra),
        math.cos(dec),
    ])
    east = np.asarray([-math.sin(ra), math.cos(ra), 0.0])
    icrs_to_galactic = np.asarray([
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [0.4941094278755837, -0.4448296299600112, 0.7469822444972180],
        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669],
    ])
    galactic_direction = icrs_to_galactic @ direction
    longitude = math.atan2(galactic_direction[1], galactic_direction[0])
    latitude = math.asin(float(np.clip(galactic_direction[2], -1.0, 1.0)))
    increasing_l = np.asarray([-math.sin(longitude), math.cos(longitude), 0.0])
    increasing_b = np.asarray([
        -math.sin(latitude) * math.cos(longitude),
        -math.sin(latitude) * math.sin(longitude),
        math.cos(latitude),
    ])
    north_galactic = icrs_to_galactic @ north
    east_galactic = icrs_to_galactic @ east
    return np.asarray([
        [increasing_l @ north_galactic, increasing_l @ east_galactic],
        [increasing_b @ north_galactic, increasing_b @ east_galactic],
    ])


__all__ = [
    "ConditionalParallaxModel",
    "ParameterizationConfig",
    "ParameterizationPlan",
    "build_parameterization",
    "compute_fisher_transform",
    "fit_conditional_parallax",
    "galactic_tangent_basis",
    "parallax_is_ring_like",
]
