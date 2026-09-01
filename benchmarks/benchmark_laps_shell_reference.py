"""Standalone LAPS reference pre-run benchmark (does not alter production drivers)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from moasarc.laps import ShellFlowConfig, build_lightcurve_reference


def banana_chi2(rows):
    rows = np.asarray(rows, dtype=float)
    one = rows.ndim == 1
    rows = np.atleast_2d(rows)
    x, y = rows[:, 0], rows[:, 1]
    value = (x / 1.5) ** 2 + ((y - 0.35 * (x * x - 1.0)) / 0.45) ** 2
    return float(value[0]) if one else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/laps_shell_reference_toy/reference.npz"))
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reference = build_lightcurve_reference(
        banana_chi2, [0.0, -0.35],
        config=ShellFlowConfig(seed=args.seed, proposals_per_shell=4000),
    )
    reference.save(args.output)
    print(json.dumps([diagnostic.__dict__ for diagnostic in reference.diagnostics], indent=2))


if __name__ == "__main__":
    main()
