"""Build and compare a shell-flow q_Y for the Roman caustic fixture.

This is intentionally a diagnostic pre-run.  It fixes the five gamma-space
coordinates at the full posterior MAP, evaluates only the profiled
light-curve likelihood in the nine non-orbital coordinates, and never changes
the PSK-gamma production driver or its posterior.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
LAPS_REPO = Path("/rogue1_8/nunota/moasarc-laps")
POSTERIOR = LAPS_REPO / "runs/psk_gamma_production_20260723_final/posterior.npz"
DRIVER_DIR = LAPS_REPO / "benchmarks"
Y_NAMES = ("t0", "tE", "u0", "rho", "q", "s", "alpha", "piEN", "piEE")


def _load_tempered_laps():
    spec = importlib.util.spec_from_file_location("moasarc_tempered_laps", REPO / "python/moasarc/tempered_reference.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _driver():
    # Use this checkout's freshly built native extension while exposing the
    # PSK-gamma helper package from its dedicated worktree to spawned workers.
    import moasarc
    lap_package = str(LAPS_REPO / "python/moasarc")
    if lap_package not in moasarc.__path__:
        moasarc.__path__.insert(0, lap_package)
    # This checkout has a legacy laps.py module; PSK-gamma needs the package
    # of the same name from the dedicated worktree.
    sys.modules.pop("moasarc.laps", None)
    if str(DRIVER_DIR) not in sys.path:
        sys.path.insert(0, str(DRIVER_DIR))
    import run_roman_caustic_physical_psk_gamma_production as driver
    return driver


def build_lightcurve_slice_model():
    """Picklable ProcessPool factory with gamma fixed at the posterior MAP."""
    import moasarc

    driver = _driver()
    posterior = np.load(POSTERIOR)
    target = posterior["bridge_log_prob"] + posterior["reference_log_prob"]
    map_theta = np.asarray(posterior["theta_samples"][np.argmax(target)], dtype=float)
    model = moasarc.Model(driver.ENGINE, event=driver._event(), physics=moasarc.Microlensing(
        parallax=True, orbital_motion="kepler", t_ref=driver._truth()["t0"],
    ))
    model.likelihood("gaussian", flux="marginalize")
    # Identity coordinates are intentional: q_Y is defined in physical y, not
    # in the production optimizer's log(q), log(s) axes.
    boxes = {
        "t0": (driver._truth()["t0"] - 1.0, driver._truth()["t0"] + 1.0),
        "tE": (15.0, 45.0), "u0": (0.005, 0.10), "rho": (0.0008, 0.008),
        "q": (1.0e-4, 1.0e-2), "s": (0.6, 1.4), "alpha": (-0.5, 0.5),
        "piEN": (-0.5, 0.5), "piEE": (-0.5, 0.5),
    }
    for name in Y_NAMES:
        model.param(name, moasarc.Uniform(*boxes[name]))
    for index, name in enumerate(driver.DEFAULT_GAMMA_TARGETS, start=len(Y_NAMES)):
        model.fixed(name, float(map_theta[index]))
    return model


def _plot(reference, posterior, weights, output):
    import corner
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(20260724)
    draws = reference.sample(len(posterior), rng)
    # Keep the physical sampling domain in view.  The omitted samples are the
    # deliberate safe-tail coverage, not failures of q_Y.
    finite = np.all(np.isfinite(draws), axis=1)
    draws = draws[finite]
    labels = [r"$t_0$", r"$t_E$", r"$u_0$", r"$\rho$", r"$q$", r"$s$",
              r"$\alpha$", r"$\pi_{E,N}$", r"$\pi_{E,E}$"]
    ranges = []
    for index in range(len(Y_NAMES)):
        lo, hi = np.quantile(np.r_[posterior[:, index], draws[:, index]], [0.01, 0.99])
        pad = max((hi - lo) * 0.08, 1.0e-12)
        ranges.append((lo - pad, hi + pad))
    fig = corner.corner(draws, labels=labels, range=ranges, color="#337ab7",
                        plot_datapoints=False, fill_contours=True, levels=(0.393, 0.865))
    corner.corner(posterior, weights=weights, labels=labels, range=ranges, fig=fig,
                  color="#d9534f", plot_datapoints=False, fill_contours=True,
                  levels=(0.393, 0.865))
    fig.suptitle("Roman planetary-caustic: q_Y shell-flow (blue) vs posterior (red)\n"
                 "gamma fixed at posterior MAP; q_Y includes likelihood coverage, not Galactic prior", y=1.01)
    fig.savefig(output, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPO / "runs/laps_caustic_qy_comparison_20260724")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--proposals", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20260724)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tempered_laps = _load_tempered_laps()
    from moasarc.parallel import ProcessPoolProblem
    driver = _driver()

    posterior_data = np.load(POSTERIOR)
    names = [str(item) for item in posterior_data["param_names"]]
    assert names[:9] == list(Y_NAMES), names
    target = posterior_data["bridge_log_prob"] + posterior_data["reference_log_prob"]
    map_index = int(np.argmax(target))
    y0 = np.asarray(posterior_data["theta_samples"][map_index, :9], dtype=float)
    pool = ProcessPoolProblem(build_lightcurve_slice_model, n_workers=args.workers, worker_cpu_count=1).warmup()
    base_log_prob = float(pool.log_prob(y0.tolist()))

    def chi2(rows):
        rows = np.asarray(rows, dtype=float)
        one = rows.ndim == 1
        rows = np.atleast_2d(rows)
        log_prob = np.asarray(pool.log_prob_batch(rows.tolist()), dtype=float)
        value = np.full(len(rows), np.inf)
        finite = np.isfinite(log_prob)
        value[finite] = -2.0 * log_prob[finite]
        return float(value[0]) if one else value

    try:
        config = tempered_laps.TemperedReferenceConfig(
            seed=args.seed, max_shells=5, n_temperatures=12, sweeps=args.proposals,
            burn_in=max(20, args.proposals // 4), thin=4, min_shell_points=20,
            tail_fraction=0.03,
        )
        reference, tempering = tempered_laps.build_tempered_lightcurve_reference(
            chi2, y0, config=config, parameter_names=Y_NAMES,
            bounds={"t0": (driver._truth()["t0"] - 1.0, driver._truth()["t0"] + 1.0),
                    "u0": (0.005, 0.10), "rho": (0.0008, 0.008), "q": (1e-4, 1e-2),
                    "s": (0.6, 1.4), "alpha": (-0.5, 0.5), "piEN": (-0.5, 0.5), "piEE": (-0.5, 0.5)},
        )
    finally:
        pool.shutdown()
    reference.save(args.output / "qy_reference.npz")
    posterior = np.asarray(posterior_data["theta_samples"][:, :9], dtype=float)
    weights = np.asarray(posterior_data["weights"], dtype=float)
    weights /= weights.sum()
    _plot(reference, posterior, weights, args.output / "qy_vs_posterior_corner.png")
    report = {
        "posterior": str(POSTERIOR), "map_index": map_index,
        "y0": dict(zip(Y_NAMES, y0.tolist())), "log_prob_y0": base_log_prob,
        "gamma_is_fixed_at_map": dict(zip(names[9:], posterior_data["theta_samples"][map_index, 9:].tolist())),
        "shell_diagnostics": [item.__dict__ for item in reference.diagnostics],
        "weights": reference.weights.tolist(), "tail_fraction": reference.config.tail_fraction,
        "tempering": tempering,
    }
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
