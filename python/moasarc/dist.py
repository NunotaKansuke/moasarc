"""Probability distributions used for moasarc model parameters.

The public namespace is ``moasarc.dist``.  The classes implement the small
physical-space density protocol required by the HMC compiler, including
support bounds and a JAX-compatible log density.
"""

from .priors import Cauchy, CmdFluxSupport, Flat, HalfCauchy, LogFlat, LogNormal, LogUniform, Normal, Prior, SoftCeiling, SoftLogUniform, Uniform

__all__ = ["Prior", "Flat", "LogFlat", "LogNormal", "HalfCauchy", "Cauchy", "CmdFluxSupport", "LogUniform", "Normal", "Uniform", "SoftLogUniform", "SoftCeiling"]
