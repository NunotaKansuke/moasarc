"""Oracle control: weighted variational Gaussian projection of production q_Y.

This does not replace the best-fit pre-run.  It is a calibration control that
answers a separate essential question: if the light-curve SVI family matches
the full target marginal, does its normalized density work in the real LAPS
q0/pocoMC bridge?  The answer separates reference wiring from microlux model
discrepancy.
"""
import json
from pathlib import Path

import numpy as np

from moasarc.variational_reference import VariationalReference


ROOT = Path("/rogue1_8/nunota/moasarc")
POSTERIOR = Path("/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz")
OUT = ROOT / "runs/production_posterior_variational_qy"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = np.load(POSTERIOR)
    y = np.asarray(data["theta_samples"][:, :9])
    weights = np.asarray(data["weights"], dtype=float)
    weights /= weights.sum()
    z = y.copy()
    z[:, (1, 3, 4, 5)] = np.log(z[:, (1, 3, 4, 5)])
    q = VariationalReference.fit(z, weights=weights, tail_fraction=0.03, tail_scale=10.0, tail_df=5.0)
    q.save(OUT / "production_distilled_qy_reference.npz")
    log_density = q.log_prob(y)
    summary = {
        "status": "complete", "source": str(POSTERIOR),
        "method": "weighted forward-KL Gaussian variational projection in q_Y latent coordinates",
        "tail_fraction": q.tail_fraction, "tail_scale": q.tail_scale,
        "production_log_prob_finite_fraction": float(np.isfinite(log_density).mean()),
        "weighted_mean_log_prob": float(weights @ log_density),
        "n_samples": len(y),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
