"""Assemble tempered microlux SVI guides into a portable q_Y reference.

The beta=1 component targets the local peak.  Lower-beta components retain
directions which become extremely thin under the caustic likelihood, so they
are kept at a deliberately small reference mass rather than treated as an
approximation to the posterior itself.
"""
import argparse
import json
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np

from moasarc.variational_reference import TemperedVariationalMixtureReference, VariationalReference


ROOT = Path("/rogue1_8/nunota/moasarc")
POSTERIOR = Path("/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/microlux_tempered_svi_reference")
    parser.add_argument("--components", type=Path, nargs="+", default=[
        ROOT / "runs/microlux_numpyro_svi_profiled_l2_core_init1e3/svi_qy.npz",
        ROOT / "runs/microlux_numpyro_svi_profiled_l2_beta1e2/svi_qy.npz",
        ROOT / "runs/microlux_numpyro_svi_profiled_l2_beta1e3/svi_qy.npz",
        ROOT / "runs/microlux_numpyro_svi_profiled_l2_beta1e4/svi_qy.npz",
    ])
    parser.add_argument("--weights", default="0.85,0.10,0.03,0.02")
    return parser.parse_args()


def weighted_quantile(values, weights, probabilities):
    order = np.argsort(values)
    return np.interp(probabilities, np.cumsum(weights[order]), values[order])


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    weights = np.asarray([float(value) for value in args.weights.split(",")])
    if len(weights) != len(args.components):
        raise ValueError("--weights must match --components")
    components = []
    metadata = []
    for path in args.components:
        values = np.load(path)
        summary = json.loads(path.with_name("summary.json").read_text())
        # A small t tail protects against contour/model discrepancy without
        # changing the Gaussian core learned at this temperature.
        components.append(VariationalReference.fit(values["latent_samples"], tail_fraction=0.03, tail_scale=8.0))
        metadata.append({"path": str(path), "beta": summary.get("likelihood_beta", 1.0), "loss_final": summary["loss_final"]})
    reference = TemperedVariationalMixtureReference(components, weights)
    reference.save(args.output / "tempered_svi_qy_reference.npz")

    production = np.load(POSTERIOR)
    posterior = production["theta_samples"][:, :9]
    posterior_weights = production["weights"].astype(float)
    posterior_weights /= posterior_weights.sum()
    draws = reference.sample(40000, np.random.default_rng(20260724))
    density = reference.log_prob(draws)
    production_density = reference.log_prob(posterior)
    qs = (0.01, 0.5, 0.99)
    posterior_quantiles = np.array([weighted_quantile(posterior[:, index], posterior_weights, qs) for index in range(9)])
    reference_quantiles = np.quantile(draws, qs, axis=0).T

    labels = [r"$t_0$", r"$t_E$", r"$u_0$", r"$\rho$", r"$q$", r"$s$", r"$\alpha$", r"$\pi_{E,N}$", r"$\pi_{E,E}$"]
    fig = corner.corner(posterior, weights=posterior_weights, labels=labels, color="black", plot_datapoints=False, levels=(0.68, 0.95))
    corner.corner(draws[::10], fig=fig, color="tab:orange", plot_datapoints=False, levels=(0.68, 0.95))
    fig.savefig(args.output / "tempered_svi_vs_production_corner.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    report = {
        "status": "complete",
        "reference": str(args.output / "tempered_svi_qy_reference.npz"),
        "components": metadata,
        "mixture_weights": reference.weights.tolist(),
        "sample_log_prob_finite_fraction": float(np.isfinite(density).mean()),
        "production_log_prob_finite_fraction": float(np.isfinite(production_density).mean()),
        "production_q01_q50_q99": posterior_quantiles.tolist(),
        "reference_q01_q50_q99": reference_quantiles.tolist(),
        "corner_plot": str(args.output / "tempered_svi_vs_production_corner.png"),
    }
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
