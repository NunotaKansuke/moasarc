"""Shared RNG-pinning helper for LAPS tests that drive pocoMC.

``pocomc.Sampler`` seeds ``numpy.random.seed`` and ``torch.manual_seed`` from
its own ``random_state=`` kwarg, but that does not cover every RNG a test
process might touch (bare stdlib ``random`` calls, or torch state left over
from a previous call in the same process). Call :func:`seed_everything`
immediately before each ``run_laps_smc``/``pocomc.Sampler`` invocation to pin
what pocoMC itself does not, so distributional-agreement assertions between
runs are reproducible instead of occasionally flaking.
"""

from __future__ import annotations

import random

__all__ = ["seed_everything"]


def seed_everything(seed: int) -> None:
    """Seed the RNGs pocoMC's own ``random_state=`` does not fully cover."""

    random.seed(seed)
    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
