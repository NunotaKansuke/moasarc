"""LAPS-SMC: Likelihood-Anchored Prior-Swap Sequential Monte Carlo.

See .note/LAPS-SMC_implementation_plan.md and
.note/LAPS-SMC_moasarc_implementation_steps.md for the design and the
phase-by-phase mapping onto moasarc.Model / gapmoe.
"""

from __future__ import annotations

from .reference import StudentTMixture

__all__ = ["StudentTMixture"]
