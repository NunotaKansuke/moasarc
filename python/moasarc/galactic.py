"""Adapters for model-owned Galactic physical priors."""

from __future__ import annotations


_PROVIDER_MODES = {"conditional", "joint_cmd"}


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

    def __init__(self, provider, *, priority=200):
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
        if metadata.get("murel_interpolation") not in {"nearest", "smooth", "none"}:
            raise ValueError("Galactic provider metadata must declare murel_interpolation")
        units = metadata.get("units")
        if not isinstance(units, dict) or any(name not in units for name in names):
            raise ValueError("Galactic provider metadata units must cover every declared name")
        if metadata.get("sampled_distance", False) and metadata["murel_interpolation"] == "nearest":
            raise ValueError(
                "sampled-distance Galactic providers require smooth murel interpolation; "
                "nearest is not HMC-safe"
            )
        calibration = metadata.get("calibration")
        if mode == "joint_cmd" and not isinstance(calibration, dict):
            raise ValueError("joint_cmd provider requires magnitude calibration metadata")
        self.provider_metadata = dict(metadata)
        self.mode = mode
        self.provider = provider
        self.names = names
        self.required_parameters = names
        self.priority = int(priority)
        self.label = "galactic_prior"

    def log_density(self, values):
        return self.provider.log_density(values)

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
        }


__all__ = []
