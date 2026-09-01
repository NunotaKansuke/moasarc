"""Build a safe q_Y from the microlux SVI benchmark and compare to production."""
import json
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np

from moasarc.variational_reference import PARAMETER_NAMES, VariationalReference


ROOT = Path("/rogue1_8/nunota/moasarc")
SVI = ROOT / "runs/microlux_numpyro_svi_profiled_stratified/svi_qy.npz"
POSTERIOR = Path("/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz")
OUT = ROOT / "runs/microlux_numpyro_svi_profiled_stratified"


def physical_to_latent(y):
    z = np.asarray(y, dtype=float).copy()
    z[:, (1, 3, 4, 5)] = np.log(z[:, (1, 3, 4, 5)])
    return z


def main():
    svi = np.load(SVI)
    # The Gaussian component is deliberately modestly expanded.  The 10% t
    # tail, 300 times wider in latent space, is what covers model discrepancy
    # (Roman-L2 and gamma are absent from this benchmark likelihood).
    reference = VariationalReference.fit(svi["latent_samples"], tail_fraction=0.10, tail_scale=300.0, tail_df=5.0)
    reference.factor *= 4.0
    reference.save(OUT / "svi_safe_qy_reference.npz")

    production = np.load(POSTERIOR)
    posterior = np.asarray(production["theta_samples"][:, :9])
    weights = np.asarray(production["weights"], dtype=float)
    weights /= weights.sum()
    rng = np.random.default_rng(20260724)
    draws = reference.sample(30000, rng)
    log_draws = reference.log_prob(draws)
    log_production = reference.log_prob(posterior)
    # Fraction of weighted production samples inside the central 99.9% range
    # of the non-tail SVI component; the tail is assessed by finite q density.
    latent_svi = svi["latent_samples"]
    latent_production = physical_to_latent(posterior)
    low, high = np.quantile(latent_svi, [0.0005, 0.9995], axis=0)
    base_covered = np.all((latent_production >= low) & (latent_production <= high), axis=1)

    # Corner plot uses robust display ranges so the intentional broad tail does
    # not hide the posterior/SVI comparison.
    labels = [r"$t_0$", r"$t_E$", r"$u_0$", r"$\rho$", r"$q$", r"$s$", r"$\alpha$", r"$\pi_{E,N}$", r"$\pi_{E,E}$"]
    fig = corner.corner(posterior, weights=weights, labels=labels, color="black", plot_datapoints=False, levels=(0.68, 0.95), title_fmt=".3g")
    corner.corner(svi["samples"], fig=fig, color="tab:orange", plot_datapoints=False, levels=(0.68, 0.95), title_fmt=".3g")
    fig.savefig(OUT / "svi_vs_production_corner.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "reference": str(OUT / "svi_safe_qy_reference.npz"),
        "component": "SVI Gaussian in log-positive latent coordinates, factor x4; 10% Student-t(df=5, scale x300) tail",
        "sample_log_prob_finite_fraction": float(np.mean(np.isfinite(log_draws))),
        "production_log_prob_finite_fraction": float(np.mean(np.isfinite(log_production))),
        "weighted_production_in_uninflated_svi_99_9pct_box": float(weights @ base_covered),
        "tail_fraction": reference.tail_fraction,
        "tail_scale": reference.tail_scale,
        "n_reference_draws": len(draws),
        "n_production_samples": len(posterior),
        "parameters": PARAMETER_NAMES,
    }
    (OUT / "safe_reference_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
