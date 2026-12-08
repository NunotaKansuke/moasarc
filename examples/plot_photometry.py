"""Plot the observed flux and the model at one retained posterior draw."""
import matplotlib.pyplot as plt
import numpy as np

import moasarc as m


def plot_light_curve(event, lens, samples):
    # Use one joint draw, preserving correlations between geometry and flux.
    values = {k: float(x[0, x.shape[1] // 2]) for k, x in samples.items()}
    if any(f"Fs_{d.name}" not in values for d in event):
        model = m.BayesModel(event=event, microlensing=lens, engine="lcbinint")
        fitted = model.likelihood("profile").predictions(values)
        for band, prediction in fitted.items():
            values[f"Fs_{band}"] = prediction.source_flux
            values[f"Fb_{band}"] = prediction.blend_flux

    grid = m.Event(sky=event.sky)
    windows = {}
    for d in event:
        times = np.unique(d.time)
        step = np.median(np.diff(times)) / 4
        seasons = np.split(times, np.flatnonzero(np.diff(times) > 5) + 1)
        grids = [np.linspace(s[0], s[-1], 1 + int(np.ceil(np.ptp(s) / step))) for s in seasons]
        windows[d.name] = np.cumsum([len(g) for g in grids[:-1]])
        t = np.concatenate(grids)
        grid.add(m.LightCurveData(t, np.zeros_like(t), np.ones_like(t), name=d.name,
                                  site=d.site, limb_darkening=d.limb_darkening))
    curves = lens.predict(grid, values, engine="lcbinint")
    fig, axes = plt.subplots(len(event), sharex=True, squeeze=False, layout="constrained")
    for ax, d in zip(axes.flat, event):
        ax.errorbar(d.time, d.flux, yerr=d.effective_flux_err, fmt=".", markersize=2,
                    linewidth=0.6, alpha=0.55)
        curve = curves[d.name]
        for t, flux in zip(np.split(curve.time, windows[d.name]),
                           np.split(np.asarray(curve.flux), windows[d.name])):
            ax.plot(t, flux, color="C1")
        ax.set_ylabel(f"{d.name} flux [µJy]")
    axes[-1, 0].set_xlabel("BJD − 2450000 [d]")
    plt.show()
