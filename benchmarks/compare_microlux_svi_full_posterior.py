"""Compare the high-order microlux SVI guide to the completed LAPS posterior."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path("/rogue1_8/nunota/moasarc")
POSTERIOR = Path("/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz")
NAMES = ("t0", "tE", "u0", "rho", "log q", "log s", "alpha", "piEN", "piEE", "g1", "g2", "g3", "lom_szs", "lom_ar")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--svi", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-plot", type=int, default=2500)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    svi = np.load(args.svi)["samples"]
    post = np.load(POSTERIOR); truth = np.asarray(post["u_samples"], float)
    weights = np.asarray(post["weights"], float); weights /= weights.sum()
    mean = weights @ truth; sd = np.sqrt(weights @ (truth - mean) ** 2)
    svi_mean, svi_sd = svi.mean(0), svi.std(0)
    report = {"names": NAMES, "svi_mean": svi_mean.tolist(), "svi_sd": svi_sd.tolist(),
              "posterior_mean": mean.tolist(), "posterior_sd": sd.tolist(),
              "mean_delta_in_posterior_sd": ((svi_mean - mean) / np.maximum(sd, 1e-12)).tolist(),
              "sd_ratio": (svi_sd / np.maximum(sd, 1e-12)).tolist(),
              "max_abs_mean_delta_sd": float(np.max(np.abs((svi_mean - mean) / np.maximum(sd, 1e-12)))),
              "median_sd_ratio": float(np.median(svi_sd / np.maximum(sd, 1e-12)))}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import corner
    rng = np.random.default_rng(20260724)
    take_svi = svi[rng.choice(len(svi), min(args.max_plot, len(svi)), replace=False)]
    take_post = truth[rng.choice(len(truth), min(args.max_plot, len(truth)), replace=True, p=weights)]
    ranges = []
    for column in range(len(NAMES)):
        lo, hi = np.quantile(np.r_[take_svi[:, column], take_post[:, column]], (.005, .995))
        pad = max((hi - lo) * .08, 1e-10); ranges.append((lo-pad, hi+pad))
    figure = corner.corner(take_post, labels=NAMES, range=ranges, color="#d9534f", plot_datapoints=False, fill_contours=True, levels=(.393,.865))
    corner.corner(take_svi, labels=NAMES, range=ranges, fig=figure, color="#337ab7", plot_datapoints=False, fill_contours=True, levels=(.393,.865))
    figure.suptitle("High-order microlux SVI (blue) vs exact LAPS posterior (red)", y=1.005)
    figure.savefig(args.output / "svi_vs_laps_corner.png", dpi=130, bbox_inches="tight")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
