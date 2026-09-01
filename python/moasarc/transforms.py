"""Optimizer-space coordinate transforms."""

from __future__ import annotations

import math


class Identity:
    name = "identity"

    @staticmethod
    def forward(value):
        """Map physical space to optimizer space."""
        return float(value)

    @staticmethod
    def inverse(value):
        """Map optimizer space to physical space."""
        return float(value)

    @staticmethod
    def log_abs_det_jacobian(value):
        """Return ``log |d physical / d optimizer|``."""
        return 0.0


class Log:
    name = "log"

    @staticmethod
    def forward(value):
        value = float(value)
        # Improper positive-domain priors legitimately expose (0, inf) as
        # optimiser bounds.  Preserve those endpoints instead of asking
        # math.log(0) to raise.
        if value == 0.0:
            return -math.inf
        if value == math.inf:
            return math.inf
        return math.log(value)

    @staticmethod
    def inverse(value):
        return math.exp(float(value))

    @staticmethod
    def log_abs_det_jacobian(value):
        return float(value)


_BUILTINS = {"identity": Identity(), "log": Log()}


def resolve_transform(transform):
    if transform is None:
        return _BUILTINS["identity"]
    if isinstance(transform, str):
        try:
            return _BUILTINS[transform]
        except KeyError as exc:
            raise ValueError(f"unknown transform {transform!r}") from exc
    required = ("forward", "inverse", "log_abs_det_jacobian")
    missing = [name for name in required if not hasattr(transform, name)]
    if missing:
        raise TypeError("transform is missing: " + ", ".join(missing))
    return transform


__all__ = ["Identity", "Log", "resolve_transform"]
