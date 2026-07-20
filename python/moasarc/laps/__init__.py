"""LAPS-SMC: Likelihood-Anchored Prior-Swap Sequential Monte Carlo.

See .note/LAPS-SMC_implementation_plan.md and
.note/LAPS-SMC_moasarc_implementation_steps.md for the design and the
phase-by-phase mapping onto moasarc.Model / gapmoe.
"""

from __future__ import annotations

from .reference import StudentTMixture
from .pocomc_adapter import ReferencePrior, build_bridge_factor, run_laps_smc
from .diagnostics import (
    pareto_k_hat,
    psis_diagnostic,
    bridge_block_diagnostics,
    projected_kepler_diagnostics,
    smc_run_diagnostics,
    run_diagnostics,
    classify_failure,
)
from .distillation import distill_step, run_distillation, fit_weighted_student_t_mixture

__all__ = [
    "StudentTMixture",
    "ReferencePrior",
    "build_bridge_factor",
    "run_laps_smc",
    "pareto_k_hat",
    "psis_diagnostic",
    "bridge_block_diagnostics",
    "projected_kepler_diagnostics",
    "smc_run_diagnostics",
    "run_diagnostics",
    "classify_failure",
    "distill_step",
    "run_distillation",
    "fit_weighted_student_t_mixture",
]

from .reference import ProductReference

__all__.append("ProductReference")

from .reference import flux_conditional_block

__all__.append("flux_conditional_block")

from .reference import IndependentPriorReference

__all__.append("IndependentPriorReference")

from .structured import (
    AnchorMixtureConditional,
    BlockLayout,
    FixedAnchorConditional,
    ProductConditional,
    StructuredReference,
)

__all__ += [
    "AnchorMixtureConditional",
    "BlockLayout",
    "FixedAnchorConditional",
    "ProductConditional",
    "StructuredReference",
]

from .orbit import orbit_block

__all__.append("orbit_block")

from .anchors import build_anchor_mixture, measure_anchor_dependence

__all__ += ["build_anchor_mixture", "measure_anchor_dependence"]

from .psk import add_psk_orbit_block, add_psk_orbital_prior, add_psk_a_bounds_prior, DEFAULT_PSK_TARGETS

__all__ += [
    "add_psk_orbit_block",
    "add_psk_orbital_prior",
    "add_psk_a_bounds_prior",
    "DEFAULT_PSK_TARGETS",
]

from .kepler_prior import KeplerPriorBlock

__all__.append("KeplerPriorBlock")
