"""Adapters for model-owned Galactic physical priors."""

from __future__ import annotations


import math


_PROVIDER_MODES = {"conditional", "joint_cmd"}
_MUREL_INTERPOLATIONS = {"nearest", "bilinear", "smoothstep", "none"}
_KNOWN_UNITS = {
    "day", "dimensionless", "rad", "kpc", "mas", "Msun", "mas/yr",
    "AU/yr (N,E)", "AU", "flux",
}


def _is_gapmoe_provider(provider):
    return any(
        cls.__module__ == "gapmoe.moasarc_provider" and cls.__name__ == "MoasarcGalaxyProvider"
        for cls in type(provider).__mro__
    )


def _source_radius_condition(provider, metadata, names, physical_adapter):
    """Select the supported static GAPMOE source-radius parameterization."""
    if (
        physical_adapter is not None or not _is_gapmoe_provider(provider)
        or metadata["mode"] != "joint_cmd" or not metadata.get("theta_star_owned")
        or metadata.get("theta_star_measure") != "log"
        or not {"DS", "DL"}.issubset(names)
    ):
        return None
    model = provider.model
    if (
        not getattr(getattr(model, "param_type", None), "uses_mu_physical", False)
        or not callable(getattr(model, "source_radius", None))
    ):
        return None
    name = provider.theta_star_name
    if name not in names or metadata["units"].get(name) != "mas":
        return None

    def moments(values):
        import jax
        import jax.numpy as jnp

        magnitudes, valid_flux = provider._magnitudes(values)
        ds = jnp.asarray(values["DS"], dtype=jnp.result_type(values["DS"], 1.0))
        context = dict(provider._context)

        def radius_summary():
            return model.source_radius(ds=ds, magnitudes=magnitudes, context=context)

        def at_supported_distance():
            radius = radius_summary()
            valid = (
                jnp.isfinite(radius.median_rsun) & (radius.median_rsun > 0)
                & jnp.isfinite(radius.sigma_log_rsun) & (radius.sigma_log_rsun > 0)
            )

            def standardized():
                # Evaluate the differentiable moments only on valid support.
                radius = radius_summary()
                mean = jnp.log(radius.median_rsun) + jnp.log(0.004650467260962157 / ds)
                return mean.astype(ds.dtype), jnp.asarray(radius.sigma_log_rsun, dtype=ds.dtype)

            return jax.lax.cond(valid, standardized, identity)

        def identity():
            zero = jnp.zeros_like(jnp.asarray(ds))
            return zero, zero + 1

        return jax.lax.cond(valid_flux & jnp.isfinite(ds) & (ds > 0),
                            at_supported_distance, identity)

    return name, moments


def _check_reference_velocity(microlensing, event, supplied):
    import numpy as np

    expected = np.asarray(microlensing.reference_velocity(event))
    supplied = np.asarray(supplied, dtype=float)
    if supplied.shape == (2,) and np.isfinite(supplied).all():
        if np.allclose(supplied, expected, rtol=0., atol=1e-8):
            return
        if microlensing.resolve_reference_observer(tuple(event)) is None:
            # The legacy gapmoe helper queries its Earth table directly at
            # BJD. Accept that established Earth-frame route as well.
            try:
                from gapmoe.EarthMotion import calc_vEarth
            except ImportError:
                pass
            else:
                legacy = calc_vEarth(microlensing.t_ref, event.sky.ra_deg, event.sky.dec_deg)
                if np.allclose(supplied, legacy, rtol=0., atol=1e-8):
                    return
    raise ValueError(
        f"Galactic vEarth={supplied.tolist()} disagrees with the microlensing parallax "
        f"reference velocity {expected.tolist()} AU/yr (N, E) at t_ref={microlensing.t_ref}. "
        "Pass the Galactic model directly and omit vEarth to derive it from the event."
    )


def _distance_support(metadata, names):
    if not metadata.get("sampled_distance") or metadata["units"].get("DS") != "kpc":
        return None
    if "DL" in names:
        if metadata["units"]["DL"] != "kpc":
            return None
        relation = "ordered"
    elif {"piEN", "piEE", "rho", "theta_star"}.issubset(names):
        relation = "parallax"
    else:
        return None

    bounds = metadata.get("distance_support_kpc")
    if bounds is None:
        return None
    limits = {name: tuple(map(float, bounds[name])) for name in ("DS", "DL")}
    if any(not (0 <= lo < hi and math.isfinite(hi)) for lo, hi in limits.values()):
        raise ValueError("Galactic distance support must be finite ascending bounds in kpc")
    return relation, limits


class _GalacticPriorTerm:
    """Expose a Galactic prior provider as one HMC log-density term.

    A provider is deliberately small at this boundary.  It declares the model
    parameters it needs through ``names`` and evaluates a scalar
    ``log_density(values)`` from the complete physical-value mapping.  The
    provider can therefore depend on source fluxes, ``theta_star``, and any
    other explicitly declared model parameters without knowing about sampler
    coordinates.
    """

    hmc_compatible = True

    def __init__(
        self, provider, *, physical_adapter=None, priority=200, derived_priors=None,
        orbit_prior=None,
    ):
        if provider is None:
            raise TypeError("model.galactic_prior() requires a provider")
        raw_names = getattr(provider, "names", None)
        if raw_names is None or isinstance(raw_names, str):
            raise TypeError(
                "Galactic prior provider must expose names as an iterable of "
                "model-parameter names"
            )
        try:
            names = tuple(raw_names)
        except TypeError as error:
            raise TypeError(
                "Galactic prior provider names must be an iterable of strings"
            ) from error
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise TypeError(
                "Galactic prior provider names must contain non-empty strings"
            )
        if len(set(names)) != len(names):
            raise ValueError("Galactic prior provider names must be unique")
        if physical_adapter is not None:
            decode_values = getattr(physical_adapter, "decode_values", None)
            if not callable(decode_values):
                raise TypeError(
                    "Galactic physical adapter must expose decode_values(values, safe=...)"
                )
            output_names = tuple(
                getattr(
                    physical_adapter,
                    "physical_output_names",
                    getattr(physical_adapter, "output_names", ()),
                )
            )
            required_model_names = tuple(
                getattr(physical_adapter, "required_model_names", ())
            )
            if not output_names:
                raise TypeError(
                    "Galactic physical adapter must declare physical_output_names"
                )
            if not required_model_names:
                raise TypeError(
                    "Galactic physical adapter must declare required_model_names"
                )
            if any(not isinstance(name, str) or not name for name in output_names):
                raise TypeError(
                    "Galactic physical adapter output names must be non-empty strings"
                )
            if any(not isinstance(name, str) or not name for name in required_model_names):
                raise TypeError(
                    "Galactic physical adapter required names must be non-empty strings"
                )
        else:
            output_names = ()
            required_model_names = ()
        log_density = getattr(provider, "log_density", None)
        if not callable(log_density):
            raise TypeError(
                "Galactic prior provider must expose log_density(values)"
            )
        metadata = getattr(provider, "metadata", None)
        metadata = metadata() if callable(metadata) else metadata
        if not isinstance(metadata, dict):
            raise TypeError(
                "Galactic prior provider must expose immutable metadata() with "
                "mode, units, event-rate ownership, and murel interpolation"
            )
        mode = metadata.get("mode")
        if mode not in _PROVIDER_MODES:
            raise ValueError("Galactic provider metadata mode must be 'conditional' or 'joint_cmd'")
        if not isinstance(metadata.get("include_event_rate"), bool):
            raise ValueError("Galactic provider metadata must declare include_event_rate")
        interpolation = metadata.get("murel_interpolation")
        # ``smooth`` is the design-era spelling; the accepted available-corner
        # implementation is canonically called ``bilinear``.
        if interpolation == "smooth":
            interpolation = "bilinear"
        if interpolation not in _MUREL_INTERPOLATIONS:
            raise ValueError("Galactic provider metadata must declare murel_interpolation")
        units = metadata.get("units")
        if not isinstance(units, dict) or any(name not in units for name in names):
            raise ValueError("Galactic provider metadata units must cover every declared name")
        unknown_units = [name for name in names if units.get(name) not in _KNOWN_UNITS]
        if unknown_units:
            raise ValueError(
                "Galactic provider metadata has unknown unit/convention for: "
                + ", ".join(unknown_units)
            )
        if metadata.get("sampled_distance", False) and interpolation == "nearest":
            raise ValueError(
                "sampled-distance Galactic providers require bilinear murel interpolation or smoothstep; "
                "nearest is not HMC-safe"
            )
        calibration = metadata.get("calibration")
        calibration_flux_names = ()
        if mode == "joint_cmd" or metadata.get("theta_star_owned"):
            calibration_flux_names = _validate_joint_calibration(calibration)
        normalized_metadata = dict(metadata)
        normalized_metadata["murel_interpolation"] = interpolation
        self.provider_metadata = normalized_metadata
        self.reference_velocity = metadata.get("reference_velocity_auyr")
        if (
            self.reference_velocity is None and _is_gapmoe_provider(provider)
            and metadata.get("context", {}).get("vEarth") is not None
        ):
            # The pinned provider exposes its required context as metadata,
            # while storing the supplied velocity in its immutable context.
            self.reference_velocity = provider._context.get("vEarth")
            if self.reference_velocity is None:
                raise ValueError("a prebuilt Galactic parallax provider requires a reference velocity")
        self.distance_support = (
            _distance_support(normalized_metadata, names)
            if physical_adapter is None else None
        )
        self.mode = mode
        self.provider = provider
        self.physical_adapter = physical_adapter
        self.physical_output_names = output_names
        self.names = names
        self.calibration_flux_names = calibration_flux_names
        self.source_radius_condition = _source_radius_condition(
            provider, normalized_metadata, names, physical_adapter
        )
        if physical_adapter is None:
            self.required_parameters = names
        else:
            self.required_parameters = tuple(dict.fromkeys(
                required_model_names
                + tuple(name for name in names if name not in output_names)
            ))
        self.priority = int(priority)
        self.label = "galactic_prior"
        # Priors on derived (decoded) physical quantities, e.g. the orbital radius.
        self.derived_priors = dict(derived_priors or {})
        if self.derived_priors and physical_adapter is None:
            raise ValueError("derived_priors require a physical_adapter")
        if physical_adapter is not None:
            known = set(output_names)
            unknown = [n for n in self.derived_priors if n not in known]
            if unknown:
                raise ValueError(
                    "derived_priors names are not physical adapter outputs: "
                    + ", ".join(unknown)
                )
        # Joint orbit-phase/eccentricity factor evaluated on the merged values.
        self.orbit_prior = orbit_prior
        if orbit_prior is not None:
            if physical_adapter is None:
                raise ValueError("orbit_prior requires a physical_adapter")
            known = set(output_names) | set(getattr(physical_adapter, "required_model_names", ()))
            missing = [n for n in orbit_prior.names if n not in known]
            if missing:
                raise ValueError(
                    "orbit_prior needs values the adapter does not see: "
                    + ", ".join(missing)
                )

    def log_density(self, values):
        if self.physical_adapter is None:
            return self.provider.log_density(values)
        import jax
        import jax.numpy as jnp

        physical, logdet = self.physical_adapter.decode_values(values, safe=True)
        merged = dict(values)
        merged.update(physical)
        # Do not call an expensive provider (for example gapmoe) when the
        # adapter has already rejected the physical state.  The model also
        # installs ``support`` as an early target guard, but keeping this
        # conditional here makes the term safe when used directly.
        return jax.lax.cond(
            jnp.isfinite(logdet),
            lambda _: self.provider.log_density(merged) + logdet + sum(
                (prior.jax_log_prob(merged[name]) for name, prior in self.derived_priors.items()),
                jnp.zeros_like(logdet),
            ) + (
                self.orbit_prior.log_density(merged)
                if self.orbit_prior is not None else jnp.zeros_like(logdet)
            ),
            lambda _: jnp.asarray(-jnp.inf, dtype=logdet.dtype),
            operand=None,
        )

    def jax_log_density(self, values):
        """JAX target hook with one, explicit adapter Jacobian."""

        return self.log_density(values)

    def support(self, values):
        """Return a cheap pre-likelihood support check for an adapted prior.

        Physical adapters may expose ``support_values`` to reject an invalid
        state without constructing their full Jacobian.  The target uses this
        hook as a short-circuit before any expensive likelihood term.  Older
        adapters without the optional hook remain valid and simply return
        ``True`` here.
        """

        if self.physical_adapter is None:
            import jax.numpy as jnp

            return jnp.asarray(True)
        check = getattr(self.physical_adapter, "support_values", None)
        if not callable(check):
            import jax.numpy as jnp

            return jnp.asarray(True)
        return check(values)

    def suggest_initial_values(self, values):
        suggest = getattr(self.provider, "suggest_initial_values", None)
        if suggest is None:
            return {}
        if not callable(suggest):
            raise TypeError("Galactic prior provider suggest_initial_values must be callable")
        result = suggest(values)
        if result is None:
            return {}
        if not hasattr(result, "items"):
            raise TypeError(
                "Galactic prior provider suggest_initial_values() must return a mapping"
            )
        return dict(result)

    def metadata(self):
        provider_metadata = getattr(self.provider, "metadata", None)
        if callable(provider_metadata):
            provider_metadata = provider_metadata()
        return {
            "provider": type(self.provider).__name__,
            "parameters": list(self.names),
            "provider_metadata": provider_metadata,
            "physical_adapter": (
                self.physical_adapter.metadata()
                if self.physical_adapter is not None else None
            ),
            "orbit_prior": (
                self.orbit_prior.metadata()
                if self.orbit_prior is not None else None
            ),
        }


__all__ = []


def _validate_joint_calibration(calibration):
    if not isinstance(calibration, dict):
        raise ValueError("joint_cmd provider requires magnitude calibration metadata")
    bands = calibration.get("bands")
    reference = calibration.get("reference_band")
    color_bands = calibration.get("color_bands")
    if not isinstance(bands, dict) or not isinstance(reference, str):
        raise ValueError("joint_cmd calibration must declare bands and reference_band")
    if not isinstance(color_bands, (tuple, list)) or len(color_bands) != 2:
        raise ValueError("joint_cmd calibration must declare two color_bands")
    if reference not in color_bands:
        raise ValueError("joint_cmd calibration reference_band must be a color band")
    required_bands = set(color_bands) | {reference}
    if set(bands) != required_bands:
        raise ValueError("joint_cmd calibration must cover exactly two CMD bands")
    flux_names = []
    # This order also becomes the sampler's parameter order. A set varies
    # with the Python hash seed across independent chains and saved runs.
    for band in color_bands:
        item = bands[band]
        if not isinstance(item, dict):
            raise ValueError(f"joint_cmd calibration for {band!r} must be a mapping")
        name = item.get("flux_name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"joint_cmd calibration for {band!r} needs flux_name")
        flux_names.append(name)
        for key in ("zero_point", "flux_unit", "extinction_convention"):
            if key not in item:
                raise ValueError(f"joint_cmd calibration for {band!r} needs {key}")
    if len(set(flux_names)) != 2:
        raise ValueError("joint_cmd calibration requires two independent source fluxes")
    return tuple(flux_names)
