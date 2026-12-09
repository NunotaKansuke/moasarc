"""Compatibility imports for the GAPMOE source-star models used by MOASARC."""

from gapmoe.source_star import (
    ROMAN_AB_MINUS_VEGA,
    ROMAN_ISOCHRONE_TABLE,
    IsochroneRadius,
    StellarModel,
    ThetaStarEstimate,
    _SurfaceBrightness,  # historical pickle path
    log_radius_density,
    marginal_log_radius_density,
    theta_star_from_cmd,
)

__all__ = [
    "ROMAN_AB_MINUS_VEGA", "ROMAN_ISOCHRONE_TABLE", "IsochroneRadius",
    "StellarModel", "ThetaStarEstimate", "log_radius_density",
    "marginal_log_radius_density", "theta_star_from_cmd",
]
