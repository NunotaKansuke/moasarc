"""Shared displays for the RMDC worked examples."""

import arviz as az
import corner
import matplotlib.pyplot as plt
import numpy as np


def summary(result, keys):
    print("Divergences:", result.divergences)
    print("Cadence:", result.diagnostics["cadence"])
    return az.summary(az.from_dict(posterior={k: np.asarray(result.samples[k]) for k in keys}),
                      hdi_prob=.68, round_to=5)


def show_corner(result, keys, injected):
    values = np.column_stack([np.asarray(result.samples[k]).ravel() for k in keys])
    epoch = int(np.median(values[:, 0]))
    values[:, 0] -= epoch
    labels = [f"$t_0$ − {epoch} [d]", r"$t_E$ [d]", r"$u_0$", r"$\alpha$ [rad]",
              r"$s$", r"$q$", r"$\rho$", r"$\pi_{E,N}$", r"$\pi_{E,E}$"]
    truth = [injected.get(k) for k in keys]
    if truth[0] is not None:
        truth[0] -= epoch
    limits = [(float(min(x.min(), v)), float(max(x.max(), v))) if v is not None
              else (float(x.min()), float(x.max())) for x, v in zip(values.T, truth)]
    corner.corner(values, labels=labels[:len(keys)], truths=truth, range=limits)
    plt.show()
