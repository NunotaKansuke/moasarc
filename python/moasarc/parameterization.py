"""Built-in HMC parameterizations.

Users describe physical parameters and priors.  moasarc owns the sampler
coordinates: scalar support transforms are selected from the prior and
coupled microlensing charts are selected by :class:`ParameterizationConfig`.
There is intentionally no public arbitrary-reparameterization callback.
The MB21333-compatible ``velocity_stereographic`` block is the one explicit
three-coordinate orbit hook. Its event-side circular physical adapter lives in
``moasarc.orbit_physics`` so this sampler layer does not own a likelihood or a
gapmoe physical Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ._galactic_distance import GalacticDistanceBlock
from .priors import Flat, LogFlat, LogNormal, LogUniform, Normal, Uniform
from .orbit import VELOCITY_STEREOGRAPHIC, VelocityStereographicOrbitChart


_PARALLAX_NAMES = ("piEN", "piEE")


@dataclass(frozen=True)
class ParameterizationConfig:
    """Small set of supported sampler-chart choices.

    ``parallax='auto'`` selects Gaussian latent coordinates for a uniform
    amplitude starting at zero and radial-square coordinates for a positive lower limit. Otherwise NUTS can fit an ``lb_conditional`` chart
    when a direct pilot shows a ring-like posterior.  ``orbit`` selects an orbit-coordinate
    family; ``velocity_stereographic`` is a reusable coordinate hook for the
    MB21333 chart and does not replace the existing ``q`` reservation.
    ``timescale_invariants`` samples ``log tE``, ``tE*u0``, ``log(tE*rho)`` and
    ``log(tE*q)`` in place of ``tE``, ``u0``, ``rho`` and ``q``; the physical
    priors are still evaluated on the decoded values and the chart Jacobian is
    included, so the target density is unchanged.
    """

    parallax: str = "auto"
    orbit: str = "auto"
    conditional_harmonics: int = 5
    orbit_chart: VelocityStereographicOrbitChart | None = None
    orbit_adapter: Any = None
    timescale_invariants: bool = False

    def __post_init__(self):
        if not isinstance(self.timescale_invariants, bool):
            raise TypeError("timescale_invariants must be a bool")
        if self.parallax not in {"auto", "direct", "radial_square", "gaussian_radial", "lb_logpolar", "lb_conditional"}:
            raise ValueError(
                "parallax must be 'auto', 'direct', 'radial_square', 'gaussian_radial', 'lb_logpolar', or "
                "'lb_conditional'"
            )
        if self.orbit not in {
            "auto", "linear", "q", VELOCITY_STEREOGRAPHIC, "circular", "kepler"
        }:
            raise ValueError(
                "orbit must be 'auto', 'linear', 'q', 'circular', 'kepler', or "
                "'velocity_stereographic'"
            )
        if self.orbit_chart is not None and not isinstance(
            self.orbit_chart, VelocityStereographicOrbitChart
        ):
            raise TypeError("orbit_chart must be a VelocityStereographicOrbitChart")
        if self.orbit == VELOCITY_STEREOGRAPHIC and self.orbit_chart is None:
            object.__setattr__(
                self,
                "orbit_chart",
                VelocityStereographicOrbitChart(),
            )
        if self.orbit != VELOCITY_STEREOGRAPHIC and self.orbit_chart is not None:
            raise ValueError(
                "orbit_chart is only valid with orbit='velocity_stereographic'"
            )
        if self.orbit in {"circular", "kepler", "q"} and self.orbit_adapter is None:
            raise ValueError(
                f"orbit={self.orbit!r} requires an explicit orbit_adapter"
            )
        if self.orbit not in {"circular", "kepler", "q"} and self.orbit_adapter is not None:
            raise ValueError(
                "orbit_adapter is only valid with orbit='circular', 'kepler' or 'q'"
            )
        if self.orbit_adapter is not None:
            kind = getattr(self.orbit_adapter, "kind", None)
            if kind != self.orbit:
                raise ValueError(
                    f"orbit_adapter kind {kind!r} does not match orbit={self.orbit!r}"
                )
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

    def decode(self, coordinates):
        raise NotImplementedError

    def encode(self, values: Mapping[str, float]):
        raise NotImplementedError

    def metadata(self):
        return {"kind": type(self).__name__, "physical": list(self.names)}


class _IdentityBlock(_Block):
    def __init__(self, name):
        self.names = (name,)
        self.coordinate_names = (f"z_{name}",)

    def decode(self, coordinates):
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

    def decode(self, coordinates):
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

    def decode(self, coordinates):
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


class _ConditionalSourceRadiusBlock(_LogBlock):
    """Standardize log(theta_star) with the source CMD at the decoded distance."""

    def __init__(self, name, moments, fixed):
        super().__init__(name)
        self.coordinate_names = (f"z_{name}_conditional",)
        self.moments = moments
        self.fixed = dict(fixed)

    def decode(self, coordinates, values):
        import jax.numpy as jnp

        center, scale = self.moments({**self.fixed, **values})
        log_radius = center + scale * coordinates[0]
        return {self.names[0]: jnp.exp(log_radius)}, log_radius + jnp.log(scale)

    def encode(self, values):
        log_radius = super().encode(values)[0]
        center, scale = self.moments({**self.fixed, **values})
        return np.asarray([(log_radius - float(center)) / float(scale)])

    def metadata(self):
        return {**_Block.metadata(self), "kind": "conditional_source_radius"}


class _TimescaleInvariantBlock(_Block):
    """``log tE``, ``tE*u0``, ``log(tE*rho)``, ``log(tE*q)`` sampler chart.

    ``u0``, ``rho`` and ``q`` degenerate with ``tE`` along the light-curve
    valley, but their products with ``tE`` are well constrained.  With
    ``a=log tE, b=tE*u0, c=log(tE*rho), d=log(tE*q)`` the decoded values are
    ``tE=e^a, u0=b e^-a, rho=e^(c-a), q=e^(d-a)``.  The map is triangular, so
    ``|d(tE,u0,rho,q)/d(a,b,c,d)| = rho*q`` and the density of the physical
    priors transforms exactly (a flat ``u0`` prior becomes ``e^-a`` in ``b``).
    The coordinates are unbounded; any box support of the physical priors acts
    as a hard wall.  ``u0``, ``rho`` and ``q`` are optional members.
    """

    _LABELS = {
        "tE": "z_log_tE",
        "u0": "z_tE_u0",
        "rho": "z_log_tE_rho",
        "q": "z_log_tE_q",
    }

    def __init__(self, names):
        names = tuple(names)
        if not names or names[0] != "tE":
            raise ValueError("timescale invariants require tE first")
        self.names = names
        self.coordinate_names = tuple(self._LABELS[name] for name in names)

    def decode(self, coordinates):
        import jax.numpy as jnp

        log_tE = coordinates[0]
        values = {"tE": jnp.exp(log_tE)}
        logdet = jnp.asarray(0.0, dtype=coordinates.dtype)
        for position, name in enumerate(self.names[1:], start=1):
            coordinate = coordinates[position]
            if name == "u0":
                values["u0"] = coordinate * jnp.exp(-log_tE)
            else:
                log_value = coordinate - log_tE
                values[name] = jnp.exp(log_value)
                logdet = logdet + log_value
        return values, logdet

    def encode(self, values):
        tE = float(values["tE"])
        if not math.isfinite(tE) or tE <= 0.0:
            raise ValueError("initial tE must be finite and positive")
        encoded = [math.log(tE)]
        for name in self.names[1:]:
            value = float(values[name])
            if not math.isfinite(value):
                raise ValueError(f"initial {name} must be finite")
            if name == "u0":
                encoded.append(tE * value)
                continue
            if value <= 0.0:
                raise ValueError(f"initial {name} must be positive")
            encoded.append(math.log(tE * value))
        return np.asarray(encoded)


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

    def decode(self, coordinates):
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


class _SourceBaselineBlock(_Block):
    """Joint source/baseline chart with physical ``Fb`` outputs.

    The physical light-curve model remains

    ``F = Fs * A + Fb``.

    The sampler instead carries one source-flux ratio chart and one
    baseline-flux coordinate per dataset.  Decoding applies

    ``Fbase = Fs + Fb`` and returns ``Fb = Fbase - Fs``.

    The transformation has unit determinant from ``(Fs, Fbase)`` to
    ``(Fs, Fb)``; only the source-ratio Jacobian and the explicit affine
    baseline scales contribute to the chart log determinant.
    """

    def __init__(self, source_names, reference_name, blend_names, initial, parameters):
        self.source_block = _SourceFluxRatioBlock(
            source_names, reference_name, initial
        )
        self.source_names = tuple(source_names)
        self.blend_names = tuple(blend_names)
        if len(self.source_names) != len(self.blend_names):
            raise ValueError(
                "baseline_source chart requires one blend flux per source flux"
            )
        if any(
            not name.startswith("Fs_") or name[3:] != blend[3:]
            for name, blend in zip(self.source_names, self.blend_names)
        ):
            raise ValueError(
                "baseline_source chart source/blend names must match by dataset"
            )

        parameter_by_name = {parameter.name: parameter for parameter in parameters}
        missing = [name for name in self.blend_names if name not in parameter_by_name]
        if missing:
            raise ValueError(
                "baseline_source chart requires sampled blend parameters: "
                + ", ".join(missing)
            )

        self.baseline_centers = {}
        self.baseline_scales = {}
        for source_name, blend_name in zip(self.source_names, self.blend_names):
            source = float(initial[source_name])
            blend = float(initial[blend_name])
            center = source + blend
            if not math.isfinite(center):
                raise ValueError(
                    f"initial baseline {blend_name!r} must be finite"
                )
            prior = parameter_by_name[blend_name].prior
            scale = getattr(prior, "sigma", 1.0)
            scale = float(scale)
            if not math.isfinite(scale) or scale <= 0.0:
                scale = 1.0
            self.baseline_centers[blend_name] = center
            self.baseline_scales[blend_name] = scale

        self.names = self.source_names + self.blend_names
        self.baseline_coordinate_names = tuple(
            f"z_Fbase_{blend_name[3:]}" for blend_name in self.blend_names
        )
        self.coordinate_names = (
            self.source_block.coordinate_names + self.baseline_coordinate_names
        )

    def decode(self, coordinates):
        import jax.numpy as jnp

        source_dimension = self.source_block.dimension
        source_values, logdet = self.source_block.decode(
            coordinates[:source_dimension]
        )
        values = dict(source_values)
        for index, (source_name, blend_name) in enumerate(
            zip(self.source_names, self.blend_names)
        ):
            scale = self.baseline_scales[blend_name]
            baseline = (
                self.baseline_centers[blend_name]
                + scale * coordinates[source_dimension + index]
            )
            values[blend_name] = baseline - values[source_name]
            logdet = logdet + jnp.log(jnp.asarray(abs(scale), dtype=coordinates.dtype))
        return values, logdet

    def encode(self, values):
        source_coordinates = self.source_block.encode(values)
        baseline_coordinates = []
        for source_name, blend_name in zip(self.source_names, self.blend_names):
            baseline = float(values[source_name]) + float(values[blend_name])
            center = self.baseline_centers[blend_name]
            scale = self.baseline_scales[blend_name]
            if not math.isfinite(baseline):
                raise ValueError(f"initial baseline {blend_name!r} must be finite")
            baseline_coordinates.append((baseline - center) / scale)
        return np.concatenate((source_coordinates, np.asarray(baseline_coordinates)))

    def metadata(self):
        return {
            "kind": "source_baseline",
            "physical": list(self.names),
            "source": self.source_block.metadata(),
            "baseline_names": list(self.blend_names),
            "baseline_centers": dict(self.baseline_centers),
            "baseline_scales": dict(self.baseline_scales),
        }


class _IntervalBlock(_Block):
    def __init__(self, name, lower, upper):
        self.names = (name,)
        self.coordinate_names = (f"z_bounded_{name}",)
        self.lower = float(lower)
        self.upper = float(upper)

    def decode(self, coordinates):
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

    def decode(self, coordinates):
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


class _GaussianRadialBlock(_Block):
    """Rayleigh CDF transports a standard Gaussian pair to a uniform radius."""
    names = _PARALLAX_NAMES
    coordinate_names = ("z_piEN", "z_piEE")

    def __init__(self, upper):
        self.upper = upper

    def decode(self, coordinates, *, include_prior=False):
        import jax.numpy as jnp

        squared = jnp.dot(coordinates, coordinates)
        amplitude = -self.upper * jnp.expm1(-0.5 * squared)
        safe_radius = jnp.sqrt(jnp.where(squared > 0, squared, 1.0))
        pi = coordinates * (amplitude / safe_radius)
        if include_prior:
            # Analytic limit at the origin, where log |J| and log p(pi)
            # separately diverge. No second Gaussian prior is added.
            measure = -math.log(2 * math.pi) - 0.5 * squared
        else:
            measure = jnp.log(amplitude) + math.log(self.upper) - 0.5 * squared
        return dict(zip(self.names, pi)), measure

    def encode(self, values):
        pi = np.array([values[k] for k in self.names], dtype=float)
        amplitude = math.hypot(*pi)
        if not amplitude < self.upper:
            raise ValueError("gaussian_radial requires amplitude below its upper limit")
        if amplitude == 0:
            return np.zeros(2)
        radius = math.sqrt(-2 * math.log1p(-amplitude / self.upper))
        return (pi / amplitude) * radius

    def metadata(self):
        return {**super().metadata(), "upper": self.upper}


class _RadialSquareBlock(_Block):
    names = _PARALLAX_NAMES
    coordinate_names = ("w_piEN", "w_piEE")

    def decode(self, coordinates):
        import jax.numpy as jnp

        radius = jnp.hypot(coordinates[0], coordinates[1])
        pi = coordinates * radius
        return dict(zip(self.names, pi)), math.log(2.0) + 2 * jnp.log(radius)

    def encode(self, values):
        pi = np.array([values[name] for name in self.names], dtype=float)
        radius = math.hypot(*pi)
        if not (math.isfinite(radius) and radius > 0):
            raise ValueError("radial_square requires finite nonzero initial parallax")
        return pi / math.sqrt(radius)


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

    def decode(self, coordinates):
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

    def decode(self, coordinates):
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


class _VelocityStereographicBlock(_Block):
    """Coupled block for a target written in old manual orbit coordinates."""

    def __init__(self, chart: VelocityStereographicOrbitChart):
        self.chart = chart
        self.names = tuple(chart.old_coordinate_order)
        self.coordinate_names = tuple(chart.coordinate_order)

    def decode(self, coordinates):
        old = self.chart.decode(coordinates)
        return dict(zip(self.names, old)), self.chart.log_abs_det_jacobian(coordinates)

    def encode(self, values):
        old = np.asarray([values[name] for name in self.names], dtype=float)
        return np.asarray(self.chart.encode(old), dtype=float)

    def metadata(self):
        result = self.chart.metadata()
        result["kind"] = "velocity_stereographic_orbit"
        result["physical_names"] = list(self.names)
        return result


class _OrbitRawBlock(_Block):
    """Raw scalar-prior block followed by an adapter-owned derived map."""

    def __init__(self, parameters, initial):
        self._blocks = tuple(_scalar_block(parameter) for parameter in parameters)
        self.names = tuple(parameter.name for parameter in parameters)
        self.coordinate_names = tuple(
            name for block in self._blocks for name in block.coordinate_names
        )
        self._initial = dict(initial)

    @property
    def dimension(self):
        return sum(block.dimension for block in self._blocks)

    def decode(self, coordinates):
        import jax.numpy as jnp

        values = {}
        logdet = jnp.asarray(0.0, dtype=jnp.asarray(coordinates).dtype)
        offset = 0
        for block in self._blocks:
            decoded, block_logdet = block.decode(
                coordinates[offset:offset + block.dimension]
            )
            values.update(decoded)
            logdet = logdet + block_logdet
            offset += block.dimension
        return values, logdet

    def encode(self, values):
        return np.concatenate([block.encode(values) for block in self._blocks])

    def metadata(self):
        return {
            "kind": "orbit_raw",
            "physical": list(self.names),
            "coordinate_names": list(self.coordinate_names),
            "blocks": [block.metadata() for block in self._blocks],
        }


class _OrbitAdapterBlock(_Block):
    """Adapter route whose scalar block emits raw values for post-decode use."""

    def __init__(self, adapter, raw_block):
        self.adapter = adapter
        self.raw_block = raw_block
        self.names = tuple(raw_block.names)
        self.coordinate_names = tuple(raw_block.coordinate_names)

    @property
    def dimension(self):
        return self.raw_block.dimension

    def decode(self, coordinates):
        return self.raw_block.decode(coordinates)

    def encode(self, values):
        return self.raw_block.encode(values)

    def metadata(self):
        result = self.adapter.metadata()
        result["kind"] = "orbit_adapter"
        result["raw_block"] = self.raw_block.metadata()
        return result


class ParameterizationPlan:
    """Concrete built-in mapping from sampler coordinates to physical values."""

    def __init__(
        self,
        parameters,
        blocks,
        initial_values,
        config,
        *,
        orbit_chart=None,
        orbit_adapter=None,
    ):
        self.parameters = tuple(parameters)
        self.blocks = tuple(blocks)
        self.config = config
        self.orbit_chart = orbit_chart
        self.orbit_adapter = orbit_adapter
        self._initial_values = dict(initial_values)
        self.coordinate_names = tuple(
            name for block in self.blocks for name in block.coordinate_names
        )
        self.physical_names = tuple(parameter.name for parameter in self.parameters)
        self.derived_names = tuple(
            getattr(orbit_adapter, "physical_output_names", ())
            if orbit_adapter is not None else ()
        )
        if set(self.physical_names) & set(self.derived_names):
            raise ValueError(
                "orbit adapter derived outputs cannot also be independently sampled: "
                + ", ".join(sorted(set(self.physical_names) & set(self.derived_names)))
            )
        self.output_names = self.physical_names + tuple(
            name for name in self.derived_names if name not in self.physical_names
        )
        if len(self.coordinate_names) != len(self.physical_names):
            raise RuntimeError("parameterization changed target dimension")

    @property
    def dimension(self):
        return len(self.coordinate_names)

    def decode(self, position, *, context=None, include_gaussian_radial_prior=False):
        import jax.numpy as jnp

        position = jnp.asarray(position)
        if position.shape != (self.dimension,):
            raise ValueError(
                f"sampler position has shape {position.shape}; expected "
                f"({self.dimension},)"
            )
        values = {}
        logdet = jnp.asarray(0.0, dtype=position.dtype)
        offset = 0
        for block in self.blocks:
            coordinates = position[offset:offset + block.dimension]
            if isinstance(block, (_ConditionalSourceRadiusBlock, GalacticDistanceBlock)):
                decoded, block_logdet = block.decode(coordinates, values)
            elif include_gaussian_radial_prior and isinstance(block, _GaussianRadialBlock):
                decoded, block_logdet = block.decode(coordinates, include_prior=True)
            else:
                decoded, block_logdet = block.decode(coordinates)
            values.update(decoded)
            logdet = logdet + block_logdet
            offset += block.dimension
        if self.orbit_adapter is not None:
            adapter_context = dict(context or {})
            adapter_context.update(values)
            # The adapter evaluates a finite stabilized branch for invalid
            # physical contexts and returns ``-inf`` through its validity
            # mask.  This keeps reverse-mode gradients out of NaN intermediates
            # while preserving the target's hard support contract.
            derived, adapter_logdet = self.orbit_adapter.decode_values(
                adapter_context, safe=True
            )
            values.update(derived)
            logdet = logdet + adapter_logdet
        return values, logdet

    def encode(self, values: Mapping[str, float]):
        merged = dict(self._initial_values)
        merged.update(values)
        return np.concatenate([block.encode(merged) for block in self.blocks])

    @property
    def initial_position(self):
        return self.encode({})

    def metadata(self):
        result = {
            "coordinate_names": list(self.coordinate_names),
            "physical_names": list(self.physical_names),
            "derived_names": list(self.derived_names),
            "output_names": list(self.output_names),
            "parallax": self.config.parallax,
            "orbit": self.config.orbit,
            "blocks": [block.metadata() for block in self.blocks],
        }
        if self.orbit_chart is not None:
            result["orbit_chart"] = self.orbit_chart.metadata()
        if self.orbit_adapter is not None:
            result["orbit_adapter"] = self.orbit_adapter.metadata()
        return result

    def compose_orbit_target(self, old_target):
        """Compose an old-coordinate target when a velocity chart is selected."""

        if self.orbit_chart is None:
            return old_target
        return self.orbit_chart.compose_target(old_target)


def _prior_initial(prior):
    if isinstance(prior, Normal):
        return prior.mean
    if isinstance(prior, LogUniform):
        return math.sqrt(prior.lower * prior.upper)
    if isinstance(prior, Uniform):
        return 0.5 * (prior.lower + prior.upper)
    if isinstance(prior, LogFlat):
        return 1.0
    if isinstance(prior, LogNormal):
        return prior.scale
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


def _scalar_block(parameter):
    prior = parameter.prior
    name = parameter.name
    if isinstance(prior, Normal):
        return _AffineBlock(name, prior.mean, prior.sigma)
    if isinstance(prior, LogUniform):
        return _LogIntervalBlock(name, prior.lower, prior.upper)
    if isinstance(prior, Uniform):
        return _IntervalBlock(name, prior.lower, prior.upper)
    if isinstance(prior, LogFlat):
        return _LogBlock(name)
    if isinstance(prior, LogNormal):
        return _LogBlock(name, center=math.log(prior.scale))
    if isinstance(prior, Flat):
        return _IdentityBlock(name)

    lower, upper = map(float, prior.bounds())
    is_log = getattr(prior, "optimizer_transform", "identity") == "log"
    if math.isfinite(lower) and math.isfinite(upper):
        if is_log:
            if lower <= 0.0:
                raise ValueError(f"log-domain prior for {name!r} has nonpositive bounds")
            return _LogIntervalBlock(name, lower, upper)
        return _IntervalBlock(name, lower, upper)
    if is_log:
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
    radial_bounds=None,
    distance_support=None,
    requested_initial=None,
    source_radius_condition=None,
    fixed_values=None,
):
    """Build the concrete plan selected by moasarc's supported options."""

    parameters = tuple(parameters)
    orbit_chart = config.orbit_chart
    orbit_adapter = config.orbit_adapter
    names = [parameter.name for parameter in parameters]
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
    distance_block = (
        GalacticDistanceBlock(distance_support, parameters, dict(fixed_values or {}))
        if distance_support is not None else None
    )
    skipped = set(distance_block.names) if distance_block is not None else set()
    radius_block = None
    if source_radius_condition is not None and orbit_adapter is None:
        name, moments = source_radius_condition
        if any(item.name == name and isinstance(item.prior, LogFlat) for item in parameters):
            radius_block = _ConditionalSourceRadiusBlock(name, moments, fixed_values or {})
            skipped.add(name)
    source_flux_names = ()
    source_flux_reference = None
    source_flux_parameterization = "baseline_source"
    source_flux_blend_names = ()
    if source_flux_chart is not None:
        source_flux_names = tuple(source_flux_chart["names"])
        source_flux_reference = str(source_flux_chart["reference"])
        source_flux_parameterization = str(
            source_flux_chart.get("flux_parameterization", "baseline_source")
        ).lower()
        source_flux_blend_names = tuple(
            source_flux_chart.get(
                "blend_names",
                tuple(
                    f"Fb_{name[3:]}"
                    for name in source_flux_names
                    if name.startswith("Fs_")
                ),
            )
        )
        if source_flux_parameterization not in {"independent", "baseline_source"}:
            raise ValueError(
                "source flux parameterization must be 'independent' or "
                "'baseline_source'"
            )
        missing = [name for name in source_flux_names if name not in names]
        if missing:
            raise ValueError(
                "source-flux chart requires sampled parameters: "
                + ", ".join(missing)
            )
        parameter_by_name = {parameter.name: parameter for parameter in parameters}
        for name in source_flux_names:
            lower, upper = map(float, parameter_by_name[name].prior.bounds())
            if lower < 0.0 or math.isfinite(upper):
                raise ValueError(
                    f"source flux {name!r} needs a positive, unbounded prior "
                    "for the reference-ratio HMC chart"
                )
            if getattr(
                parameter_by_name[name].prior, "optimizer_transform", "identity"
            ) != "log":
                raise ValueError(
                    f"source flux {name!r} must use a log-domain prior"
                )
        if source_flux_parameterization == "baseline_source":
            missing_blends = [
                name for name in source_flux_blend_names if name not in names
            ]
            if missing_blends:
                raise ValueError(
                    "baseline_source chart requires sampled blend parameters: "
                    + ", ".join(missing_blends)
                )
            if len(source_flux_blend_names) != len(source_flux_names):
                raise ValueError(
                    "baseline_source chart requires one blend parameter per "
                    "source flux"
                )
    velocity_chart_names = set()
    if config.orbit == VELOCITY_STEREOGRAPHIC:
        if orbit_chart is None:
            raise RuntimeError("velocity_stereographic requires an orbit chart")
        velocity_chart_names = set(orbit_chart.old_coordinate_order)
        missing = sorted(velocity_chart_names - set(names))
        if missing:
            raise ValueError(
                "velocity_stereographic target coordinates are missing: "
                + ", ".join(missing)
                + "; use chart.compose_target() for a target whose old orbit "
                "coordinates are produced by a separate physical adapter"
            )
    adapter_raw_names = set()
    adapter_inserted = False
    if orbit_adapter is not None:
        adapter_raw_names = set(orbit_adapter.sampler_coordinate_names)
        missing = sorted(adapter_raw_names - set(names))
        if missing:
            raise ValueError(
                f"{config.orbit} orbit adapter raw coordinates are missing: "
                + ", ".join(missing)
            )
        derived = set(getattr(orbit_adapter, "physical_output_names", ()))
        duplicate = sorted(derived & set(names))
        if duplicate:
            raise ValueError(
                "orbit adapter outputs must be derived, not independently sampled: "
                + ", ".join(duplicate)
            )
        if config.orbit == "circular" and not hasattr(orbit_adapter, "chart"):
            raise TypeError("circular orbit adapter must expose its velocity chart")
    chart_inserted = False
    if config.timescale_invariants:
        if "tE" not in names:
            raise ValueError("timescale_invariants requires a tE parameter")
        invariant_names = tuple(
            name for name in ("tE", "u0", "rho", "q") if name in names
        )
    else:
        invariant_names = ()
    for parameter in parameters:
        if parameter.name in skipped:
            continue
        if invariant_names and parameter.name == invariant_names[0]:
            blocks.append(_TimescaleInvariantBlock(invariant_names))
            skipped.update(invariant_names)
            continue
        if orbit_adapter is not None and parameter.name in adapter_raw_names:
            first_raw = orbit_adapter.sampler_coordinate_names[0]
            if parameter.name != first_raw:
                continue
            raw_parameters = [
                next(item for item in parameters if item.name == raw_name)
                for raw_name in orbit_adapter.sampler_coordinate_names
            ]
            if config.orbit == "circular":
                raw_block = _VelocityStereographicBlock(orbit_adapter.chart)
            else:
                raw_block = _OrbitRawBlock(raw_parameters, initial)
            blocks.append(_OrbitAdapterBlock(orbit_adapter, raw_block))
            skipped.update(adapter_raw_names)
            adapter_inserted = True
            continue
        if (
            config.orbit == VELOCITY_STEREOGRAPHIC
            and parameter.name == orbit_chart.old_coordinate_order[0]
        ):
            blocks.append(_VelocityStereographicBlock(orbit_chart))
            skipped.update(velocity_chart_names)
            chart_inserted = True
            continue
        if parameter.name in source_flux_names:
            if source_flux_parameterization == "baseline_source":
                blocks.append(
                    _SourceBaselineBlock(
                        source_flux_names,
                        source_flux_reference,
                        source_flux_blend_names,
                        initial,
                        parameters,
                    )
                )
                skipped.update(source_flux_names)
                skipped.update(source_flux_blend_names)
            else:
                blocks.append(
                    _SourceFluxRatioBlock(
                        source_flux_names, source_flux_reference, initial
                    )
                )
                skipped.update(source_flux_names)
            continue
        if parameter.name in _PARALLAX_NAMES and parallax != "direct":
            if parallax == "gaussian_radial":
                if radial_bounds is None or radial_bounds[0] != 0:
                    raise ValueError("gaussian_radial requires uniform_parallax_amplitude(0, upper)")
                block = _GaussianRadialBlock(radial_bounds[1])
            elif parallax == "radial_square":
                block = _RadialSquareBlock()
            elif parallax == "lb_logpolar":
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
            skipped.update(_PARALLAX_NAMES)
            continue
        blocks.append(_scalar_block(parameter))

    if distance_block is not None and distance_block.names:
        distance_block.fill_initial(initial, requested_initial or {})
        blocks.append(distance_block)
    if radius_block is not None:
        blocks.append(radius_block)

    if config.orbit == VELOCITY_STEREOGRAPHIC and not chart_inserted:
        raise RuntimeError("velocity_stereographic orbit block was not inserted")
    if orbit_adapter is not None and not adapter_inserted:
        raise RuntimeError(f"{config.orbit} orbit adapter block was not inserted")
    concrete = ParameterizationConfig(
        parallax=parallax,
        orbit=config.orbit,
        conditional_harmonics=config.conditional_harmonics,
        orbit_chart=orbit_chart,
        orbit_adapter=orbit_adapter,
        timescale_invariants=config.timescale_invariants,
    )
    return ParameterizationPlan(
        parameters,
        blocks,
        initial,
        concrete,
        orbit_chart=orbit_chart,
        orbit_adapter=orbit_adapter,
    )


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
    "VELOCITY_STEREOGRAPHIC",
    "ConditionalParallaxModel",
    "ParameterizationConfig",
    "ParameterizationPlan",
    "build_parameterization",
    "fit_conditional_parallax",
    "galactic_tangent_basis",
    "parallax_is_ring_like",
]
