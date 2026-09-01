"""Compare a completed pocoMC q_Y marginal against the production posterior."""
import argparse
import json
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/rogue1_8/nunota/moasarc")
PRODUCTION = Path("/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = np.load(PRODUCTION)
    candidate = np.load(args.candidate)
    x0 = baseline["theta_samples"][:, :9]
    w0 = baseline["weights"].astype(float); w0 /= w0.sum()
    x1 = candidate["theta_samples"][:, :9]
    w1 = candidate["weights"].astype(float); w1 /= w1.sum()
    m0, m1 = w0 @ x0, w1 @ x1
    s0 = np.sqrt(w0 @ (x0 - m0) ** 2)
    s1 = np.sqrt(w1 @ (x1 - m1) ** 2)
    labels = [r"$t_0$", r"$t_E$", r"$u_0$", r"$\rho$", r"$q$", r"$s$", r"$\alpha$", r"$\pi_{E,N}$", r"$\pi_{E,E}$"]
    figure = corner.corner(x0, weights=w0, labels=labels, color="black", plot_datapoints=False, levels=(0.68, 0.95))
    corner.corner(x1, weights=w1, fig=figure, color="tab:orange", plot_datapoints=False, levels=(0.68, 0.95))
    figure.savefig(args.output / "qy_pocomc_vs_production_corner.png", dpi=160, bbox_inches="tight")
    plt.close(figure)
    report = {
        "production_samples": len(x0), "candidate_samples": len(x1),
        "production_mean": m0.tolist(), "candidate_mean": m1.tolist(),
        "production_sd": s0.tolist(), "candidate_sd": s1.tolist(),
        "mean_difference_in_production_sd": ((m1 - m0) / s0).tolist(),
        "corner": str(args.output / "qy_pocomc_vs_production_corner.png"),
    }
    (args.output / "qy_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
