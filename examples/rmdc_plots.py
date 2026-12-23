"""Plots and diagnostics shared by the executed RMDC notebooks."""

import arviz as az
import corner
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

LABELS = {
    "tE": r"$t_E$ [d]", "u0": r"$u_0$", "alpha": r"$\alpha$ [rad]",
    "s": r"$s$", "q": r"$q$", "rho": r"$\rho$", "logrho": r"$\log_{10}\rho$",
    "piEN": r"$\pi_{E,N}$", "piEE": r"$\pi_{E,E}$", "piE": r"$|\pi_E|$",
    "theta_uas": r"$\theta_\star$ [$\mu$as]", "ML": r"$M_L$ [$M_\odot$]",
    "DL": r"$D_L$ [kpc]", "DS": r"$D_S$ [kpc]",
}


def diagnostics(fit):
    """Report the initializer and retained-draw diagnostics for one NUTS fit."""
    d = fit.diagnostics
    print("Initial metric", d["initialization"]["metric_method"])
    cadence = d["cadence"]
    nodes = cadence.get("nodes") or [c["nodes"] for c in cadence.get("chains", ())]
    print("Cadence", cadence["mode"], nodes)
    count = np.size(fit.samples["u0"])
    print(f"{count} draws, {d['divergences']} divergences, "
          f"{round(count * d['max_depth_fraction'])} depth hits, "
          f"{d['mean_num_steps']:.1f} mean leapfrog steps")


def recovery(samples, injection):
    """Central 68% intervals and rank diagnostics for separate NUTS chains."""
    draws = {k: np.asarray(x) for k, x in samples.items()}
    table = pd.DataFrame.from_dict({
        k: (injection.get(k), *np.quantile(x, [0.16, 0.5, 0.84])) for k, x in draws.items()
    }, orient="index", columns=["injected", "16%", "median", "84%"])
    stats = az.summary(az.from_dict(posterior=draws), kind="diagnostics", round_to="none")
    return table.join(stats[["ess_bulk", "ess_tail", "r_hat"]].round(3))


def light_curve(model, samples):
    """Predict one joint draw on uniform grids finer than the fastest cadence."""
    event = model.photometry.event
    point = {key: float(np.ravel(x)[np.size(x) // 2]) for key, x in samples.items()}
    step = min(np.median(np.diff(d.time)) for d in event) / 4
    times = np.unique(np.concatenate([d.time for d in event]))
    seasons = np.split(times, np.flatnonzero(np.diff(times) > 10) + 1)
    grids = [np.linspace(t[0], t[-1], 1 + int(np.ceil(np.ptp(t) / step))) for t in seasons]
    curves = model.predict(point, times=np.concatenate(grids))
    cuts = np.cumsum([len(t) for t in grids[:-1]])
    fig, axes = plt.subplots(len(event), 2, figsize=(10, 3 * len(event)), squeeze=False,
                             sharex="col", sharey="row", layout="constrained")
    for (full, peak), d in zip(axes, event):
        for ax in (full, peak):
            ax.errorbar(d.time, d.flux, yerr=d.effective_flux_err, fmt=".",
                        markersize=2, linewidth=0.6, alpha=0.55)
            for t, flux in zip(grids, np.split(np.asarray(curves[d.name].flux), cuts)):
                ax.plot(t, flux, color="C1", zorder=3)
        full.set_ylabel(f"{d.name} flux [µJy]")
        peak.set_xlim(point["t0"] - point["tE"] / 2, point["t0"] + point["tE"] / 2)
    for ax in axes[-1]:
        ax.set_xlabel("BJD − 2450000 [d]")
    plt.show()


def posterior(samples, injection):
    """Keep the injected value visible even if it falls outside the draws."""
    labels = dict(LABELS)
    values = np.column_stack([np.ravel(x) for x in samples.values()])
    truth = np.array([injection[k] for k in samples], dtype=float)
    if "t0" in samples:
        index = list(samples).index("t0")
        epoch = int(np.median(values[:, index]))
        values[:, index] -= epoch
        truth[index] -= epoch
        labels["t0"] = f"$t_0$ − {epoch} [d]"
    all_points = np.vstack([values, truth])
    padding = 0.04 * np.ptp(all_points, axis=0)
    limits = list(zip(all_points.min(axis=0) - padding, all_points.max(axis=0) + padding))
    corner.corner(values, labels=[labels[k] for k in samples], truths=truth, range=limits)
    plt.show()


def branch_corner(branches, combined):
    """Compare shapes within signs using the same SMC sign masses in both curves."""
    keys = ("s", "u0", "logrho", "piEN", "piEE")

    def columns(fit):
        samples = dict(fit.samples, logrho=np.log10(fit.samples["rho"]))
        return np.column_stack([np.ravel(samples[k]) for k in keys])

    local = np.vstack([columns(fit) for fit in branches])
    joint = columns(combined)
    local_weights = np.zeros(len(local))
    for sign in (-1, 1):
        mask = sign * local[:, 1] > 0
        mass = combined.weights[sign * joint[:, 1] > 0].sum()
        if not mask.any() or mass <= 0:
            raise ValueError("The signed comparison needs draws on both sides of zero")
        local_weights[mask] = mass / mask.sum()

    # Translate each sign without stretching it. Mark the omitted interval on each axis.
    impact = np.r_[local[:, 1], joint[:, 1]]
    minus, plus = impact[impact < 0], impact[impact > 0]
    width = max(np.ptp(minus), np.ptp(plus))
    gap = 0.2 * width
    ticks = np.round(np.r_[np.quantile(minus, [0.15, 0.85]), np.quantile(plus, [0.15, 0.85])], 4)

    def shift(x):
        return x + np.where(x < 0, -gap - minus.max(), gap - plus.min())

    local[:, 1] = shift(local[:, 1])
    joint[:, 1] = shift(joint[:, 1])
    points = np.vstack([local, joint])
    pad = 0.08 * np.ptp(points, axis=0)
    limits = list(zip(points.min(axis=0) - pad, points.max(axis=0) + pad))
    style = dict(labels=[LABELS[k] for k in keys], range=limits, bins=[20, 40, 20, 20, 20],
                 plot_datapoints=False, plot_density=False, no_fill_contours=True)
    fig = corner.corner(local, weights=local_weights, color="C0", **style,
                        hist_kwargs={"linestyle": "--"}, contour_kwargs={"linestyles": "--"})
    axes = np.asarray(fig.axes).reshape(len(keys), len(keys))
    tops = [ax.get_ylim()[1] for ax in axes.diagonal()]
    corner.corner(joint, weights=combined.weights, color="C1", fig=fig, **style)
    for ax, top in zip(axes.diagonal(), tops):
        ax.set_ylim(top=max(top, ax.get_ylim()[1]))

    labels = ["$" + f"{value:+.4f}" + "$" for value in ticks]
    for ax in axes[1:, 1]:
        ax.set_xticks(shift(ticks), labels=labels)
        ax.tick_params(labelbottom=ax is axes[-1, 1], labelrotation=45)
        ax.plot(0, 0, marker=r"$//$", color="black", ms=11,
                transform=ax.get_xaxis_transform(), clip_on=False)
    ax = axes[1, 0]
    ax.set_yticks(shift(ticks), labels=labels, rotation=45)
    ax.plot(0, 0, marker=r"$//$", color="black", ms=11,
            transform=ax.get_yaxis_transform(), clip_on=False)
    fig.legend(handles=[Line2D([], [], color="C0", ls="--", label="NUTS by sign"),
                        Line2D([], [], color="C1", label="SMC")],
               loc="upper right", bbox_to_anchor=(0.95, 0.95), frameon=False, fontsize=17)
    plt.show()
