"""Corner plots for the Roman planetary-caustic pocoMC production posterior.

Reads ``posterior.npz`` from a completed
``run_roman_caustic_physical_pocomc_production.py`` run and makes two plots:

1. The 14 directly-sampled light-curve parameters (``physical_samples`` in
   the npz -- log-columns already exponentiated back to linear units).
2. Physical parameters derived per-sample from ``rho``, ``piEN``, ``piEE``,
   ``q`` plus the fixture's fixed source/constants (``physical_truth.json``):
   Einstein angle, microlens parallax, lens distance, total/host lens mass,
   planet mass, and relative proper motion -- exactly the closure relations
   checked in ``tests/test_roman_caustic_physical_gulls_fixture.py``.

   The orbital elements themselves (semimajor axis, period, eccentricity,
   inclination, ...) are NOT reconstructed here: recovering them from the
   sampled gamma-space orbit fields (``g1,g2,g3,lom_szs,lom_ar``) requires
   the full Kepler-motion inversion that only exists in the separate
   ``moasarc-laps``/``gapmoe`` worktree, which this repo does not import.

Both plots overlay the fixture's truth values as reference lines/points.
"""

from __future__ import annotations

import json
from pathlib import Path

import corner
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests/data/roman_caustic_physical_gulls"
RUN_DIR = REPO / "runs/roman_caustic_physical_pocomc_production_20260722"

LC_LABELS = {
    "t0": r"$t_0$ [d]", "u0": r"$u_0$", "tE": r"$t_E$ [d]", "alpha": r"$\alpha$ [rad]",
    "rho": r"$\rho$", "s": r"$s$", "q": r"$q$", "piEN": r"$\pi_{E,N}$",
    "piEE": r"$\pi_{E,E}$", "g1": r"$g_1$ [d$^{-1}$]", "g2": r"$g_2$ [d$^{-1}$]",
    "g3": r"$g_3$ [d$^{-1}$]", "lom_szs": r"$s_z/s$", "lom_ar": r"$a/r$",
}


def _load_truth():
    truth = json.loads((FIXTURE / "physical_truth.json").read_text(encoding="utf-8"))
    state = truth["vbm_binary_light_curve_kepler"]
    values = dict(zip(state["parameter_order"], state["values"]))
    lc_truth = {
        "t0": values["t0_reduced_jd"], "u0": values["u0"],
        "tE": np.exp(values["log_tE_days"]), "alpha": values["alpha_rad"],
        "rho": np.exp(values["log_rho"]), "s": np.exp(values["log_s"]),
        "q": np.exp(values["log_q"]), "piEN": values["piEN"],
        "piEE": values["piEE"], "g1": values["w1_per_day"],
        "g2": values["w2_per_day"], "g3": values["w3_per_day"],
        "lom_szs": values["sz_over_s"], "lom_ar": values["a_over_r"],
    }
    return truth, lc_truth


def _derive_physical(physical_samples, param_names, truth):
    constants = truth["constants"]
    source = truth["source"]
    index = {name: i for i, name in enumerate(param_names)}
    rho = physical_samples[:, index["rho"]]
    piEN = physical_samples[:, index["piEN"]]
    piEE = physical_samples[:, index["piEE"]]
    q = physical_samples[:, index["q"]]
    tE = physical_samples[:, index["tE"]]

    theta_star_mas = source["theta_star_mas"]
    DS_kpc = source["distance_kpc"]
    kappa = constants["kappa_mas_per_msun"]
    earth_per_msun = constants["earth_masses_per_solar_mass"]

    thetaE_mas = theta_star_mas / rho
    piE = np.hypot(piEN, piEE)
    pi_rel_mas = thetaE_mas * piE
    DL_kpc = 1.0 / (1.0 / DS_kpc + pi_rel_mas)
    total_mass_msun = thetaE_mas / (kappa * piE)
    host_mass_msun = total_mass_msun / (1.0 + q)
    planet_mass_mearth = q * host_mass_msun * earth_per_msun
    mu_rel_masyr = thetaE_mas / tE * 365.25

    names = [
        "thetaE_mas", "piE", "DL_kpc", "total_mass_msun",
        "host_mass_msun", "planet_mass_mearth", "mu_rel_masyr",
    ]
    columns = np.stack(
        [thetaE_mas, piE, DL_kpc, total_mass_msun,
         host_mass_msun, planet_mass_mearth, mu_rel_masyr],
        axis=1,
    )

    lens = truth["lens_system"]
    planet = truth["planet"]
    truth_values = {
        "thetaE_mas": lens["theta_e_mas"], "piE": lens["pi_e"],
        "DL_kpc": lens["distance_kpc"], "total_mass_msun": lens["total_mass_msun"],
        "host_mass_msun": lens["host_mass_msun"],
        "planet_mass_mearth": planet["mass_mearth"],
        "mu_rel_masyr": lens["mu_rel_geo_masyr"],
    }
    return names, columns, truth_values


PHYS_LABELS = {
    "thetaE_mas": r"$\theta_E$ [mas]", "piE": r"$\pi_E$", "DL_kpc": r"$D_L$ [kpc]",
    "total_mass_msun": r"$M_{\rm tot}$ [$M_\odot$]",
    "host_mass_msun": r"$M_{\rm host}$ [$M_\odot$]",
    "planet_mass_mearth": r"$M_{\rm planet}$ [$M_\oplus$]",
    "mu_rel_masyr": r"$\mu_{\rm rel}$ [mas/yr]",
}


def _corner(samples, weights, labels, truths, out_path, title):
    fig = corner.corner(
        samples,
        weights=weights,
        labels=labels,
        truths=truths,
        truth_color="crimson",
        show_titles=True,
        title_fmt=".4g",
        quantiles=[0.16, 0.5, 0.84],
        label_kwargs={"fontsize": 11},
        title_kwargs={"fontsize": 9},
    )
    fig.suptitle(title, fontsize=14, y=1.02)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    data = np.load(RUN_DIR / "posterior.npz", allow_pickle=True)
    param_names = list(data["param_names"])
    physical_samples = data["physical_samples"]
    weights = data["weights"]
    normalized_weights = weights / weights.sum()

    truth, lc_truth = _load_truth()

    lc_labels = [LC_LABELS[name] for name in param_names]
    lc_truths = [lc_truth[name] for name in param_names]
    _corner(
        physical_samples, normalized_weights, lc_labels, lc_truths,
        RUN_DIR / "corner_light_curve.png",
        "Roman planetary-caustic: light-curve parameters (pocoMC posterior)",
    )
    print(f"wrote {RUN_DIR / 'corner_light_curve.png'}")

    phys_names, phys_columns, phys_truth = _derive_physical(
        physical_samples, param_names, truth
    )
    phys_labels = [PHYS_LABELS[name] for name in phys_names]
    phys_truths = [phys_truth[name] for name in phys_names]
    _corner(
        phys_columns, normalized_weights, phys_labels, phys_truths,
        RUN_DIR / "corner_physical.png",
        "Roman planetary-caustic: derived physical parameters",
    )
    print(f"wrote {RUN_DIR / 'corner_physical.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
