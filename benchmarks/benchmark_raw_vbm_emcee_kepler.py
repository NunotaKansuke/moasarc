"""Benchmark plain emcee with VBMicrolensing BinaryLightCurveKepler.

This intentionally does not import moasarc or gapmoe.  It represents a small,
conventional VBM analysis: evaluate each limb-darkened Roman band directly,
profile one source and blend flux pair per band, and sample the 14 native
parallax plus Kepler light-curve coordinates with uniform box priors.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import emcee
import numpy as np
import VBMicrolensing
import VBBinaryLensing


REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests/data/roman_fast_binary_gulls"
PHOTOMETRY = (
    FIXTURE
    / "roman_fast_binary_candidate"
    / "roman_fast_binary_candidate_0_0_9007.det.lc"
)
EPHEMERIS = REPO / "tests/data/roman_binary_orbit_gulls/roman_l2_ephemeris.csv"
RA_SEXAGESIMAL = "17:49:22.289"
DEC_SEXAGESIMAL = "-29:54:47.677"
T0 = 11662.0
BANDS = ("F146", "F087", "F213")
LIMB_DARKENING = (0.407200474, 0.511650621, 0.321603086)
NWALKERS = 32

# emcee coordinates: t0, u0, tE, alpha, log(rho), log(s), log(q), piEN,
# piEE, w1, w2, w3, sz/s, a/r.
CENTER = np.asarray([
    11662.0, 0.03, 30.0, 0.1832595714594046,
    -6.319968614080018, 0.19885085874516517, -6.907755278982137,
    0.12, -0.08, 0.000007030743672, -0.000004999275539,
    -0.004119826095, 0.26962203, 1.1061229,
])
SCALES = np.asarray([
    1.0e-4, 5.0e-6, 1.0e-3, 5.0e-6, 1.0e-5, 1.0e-5, 1.0e-5,
    2.0e-5, 2.0e-5, 1.0e-7, 1.0e-7, 1.0e-7, 2.0e-5, 2.0e-5,
])
BOUNDS = np.asarray([
    [T0 - 0.3, T0 + 0.3],
    [0.018, 0.045],
    [26.0, 35.0],
    [0.08, 0.20],
    [math.log(0.0012), math.log(0.0025)],
    [math.log(1.12), math.log(1.32)],
    [math.log(0.0006), math.log(0.0016)],
    [0.02, 0.22],
    [-0.18, 0.04],
    [-0.0015, 0.0015],
    [-0.0015, 0.0015],
    [-0.0060, -0.0020],
    [0.10, 0.45],
    [0.90, 1.30],
])

_vbm = None
_datasets = None


def _write_vbm_configuration(output: Path) -> tuple[Path, Path]:
    config = output / "vbm_config"
    satellites = config / "satellites"
    satellites.mkdir(parents=True, exist_ok=True)
    coordinates = config / "event.coordinates"
    coordinates.write_text(
        f"{RA_SEXAGESIMAL} {DEC_SEXAGESIMAL}\n", encoding="ascii"
    )
    ephemeris = np.loadtxt(EPHEMERIS, delimiter=",", comments="#")
    rows = ["$$SOE"]
    rows.extend(" ".join(map(str, row)) + " 0.0" for row in ephemeris)
    rows.append("$$EOE")
    (satellites / "satellite1.txt").write_text(
        "\n".join(rows) + "\n", encoding="ascii"
    )
    return coordinates, satellites


def _initialize(
    photometry: str,
    coordinates: str,
    satellites: str,
    use_limb_darkening: bool,
    vbm_package: str,
) -> None:
    global _vbm, _datasets
    raw = np.loadtxt(photometry, comments="#")
    datasets = []
    for observatory, configured_limb in enumerate(LIMB_DARKENING):
        selected = raw[:, 5].astype(int) == observatory
        rows = raw[selected]
        limb = configured_limb if use_limb_darkening else 0.0
        datasets.append((
            rows[:, 10] - 2450000.0,
            rows[:, 1],
            rows[:, 2],
            limb,
        ))
    _datasets = datasets

    _vbm = (
        VBMicrolensing.VBMicrolensing()
        if vbm_package == "VBMicrolensing"
        else VBBinaryLensing.VBBinaryLensing()
    )
    _vbm.Tol = 1.0e-5
    _vbm.SetObjectCoordinates(coordinates, satellites)
    _vbm.parallaxsystem = 1
    _vbm.t0_par_fixed = 1
    _vbm.t0_par = T0
    _vbm.satellite = 1


def _vbm_parameters(theta: np.ndarray) -> list[float]:
    return [
        theta[5], theta[6], theta[1], theta[3], theta[4], math.log(theta[2]),
        theta[0], theta[7], theta[8], theta[9], theta[10], theta[11],
        theta[12], theta[13],
    ]


def _profile_chi2(magnification, flux, sigma) -> float:
    weight = 1.0 / np.square(sigma)
    design = np.column_stack((magnification, np.ones_like(magnification)))
    normal = design.T @ (weight[:, None] * design)
    rhs = design.T @ (weight * flux)
    source_flux, blend_flux = np.linalg.solve(normal, rhs)
    residual = (flux - source_flux * magnification - blend_flux) / sigma
    return float(residual @ residual)


def _log_prob(theta) -> float:
    theta = np.asarray(theta, dtype=float)
    if np.any(theta <= BOUNDS[:, 0]) or np.any(theta >= BOUNDS[:, 1]):
        return float("-inf")
    parameters = _vbm_parameters(theta)
    chi2 = 0.0
    for time_values, flux, sigma, limb in _datasets:
        _vbm.a1 = limb
        magnification = np.asarray(
            _vbm.BinaryLightCurveKepler(parameters, time_values.tolist())[0],
            dtype=float,
        )
        if magnification.shape != flux.shape or not np.all(np.isfinite(magnification)):
            return float("-inf")
        chi2 += _profile_chi2(magnification, flux, sigma)
    return -0.5 * chi2


def run(args) -> int:
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    coordinates, satellites = _write_vbm_configuration(output)
    use_limb_darkening = not args.no_limb_darkening
    initializer_args = (
        str(PHOTOMETRY), str(coordinates), str(satellites), use_limb_darkening,
        args.vbm_package,
    )

    _initialize(*initializer_args)
    truth_started = time.perf_counter()
    truth_log_prob = _log_prob(CENTER)
    truth_seconds = time.perf_counter() - truth_started
    truth_chi2 = -2.0 * truth_log_prob

    rng = np.random.default_rng(args.seed)
    initial = CENTER + rng.normal(size=(NWALKERS, len(CENTER))) * SCALES
    context = mp.get_context("spawn")
    pool_started = time.perf_counter()
    with context.Pool(
        args.workers,
        initializer=_initialize,
        initargs=initializer_args,
    ) as pool:
        pool_seconds = time.perf_counter() - pool_started
        sampler = emcee.EnsembleSampler(
            NWALKERS, len(CENTER), _log_prob, pool=pool
        )
        sample_started = time.perf_counter()
        sampler.run_mcmc(initial, args.steps, progress=False)
        sample_seconds = time.perf_counter() - sample_started

    chain = sampler.get_chain()
    log_prob = sampler.get_log_prob()
    np.savez_compressed(output / "chain.npz", chain=chain, log_prob=log_prob)
    summary = {
        "implementation": f"raw {args.vbm_package}.BinaryLightCurveKepler + emcee",
        "vbm_package": args.vbm_package,
        "vbm_version": (
            getattr(VBMicrolensing, "__version__", None)
            if args.vbm_package == "VBMicrolensing" else None
        ),
        "imports_moasarc": False,
        "walkers": NWALKERS,
        "dimensions": len(CENTER),
        "steps": args.steps,
        "workers": args.workers,
        "epochs": sum(len(item[0]) for item in _datasets),
        "bands": list(BANDS),
        "limb_darkening": (
            dict(zip(BANDS, LIMB_DARKENING))
            if use_limb_darkening else dict.fromkeys(BANDS, 0.0)
        ),
        "truth_chi2": truth_chi2,
        "truth_chi2_per_dof_n_minus_6": truth_chi2 / (9145 - 6),
        "truth_evaluation_seconds": truth_seconds,
        "pool_startup_seconds": pool_seconds,
        "sampling_seconds": sample_seconds,
        "seconds_per_ensemble_step": sample_seconds / args.steps,
        "mean_acceptance_fraction": float(np.mean(sampler.acceptance_fraction)),
        "finite_chain": bool(np.all(np.isfinite(chain))),
        "finite_log_prob": bool(np.all(np.isfinite(log_prob))),
        "best_log_prob": float(np.max(log_prob)),
        "tolerance": 1.0e-5,
        "flux_treatment": "weighted least-squares profile of Fs and Fb per band",
        "physical_prior": False,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument(
        "--no-limb-darkening",
        action="store_true",
        help="set VBM.a1=0 in every band (uniform-brightness finite source)",
    )
    parser.add_argument(
        "--vbm-package",
        choices=("VBMicrolensing", "VBBinaryLensing"),
        default="VBMicrolensing",
        help="select the current or legacy Python VBM package",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.workers < 1:
        parser.error("steps and workers must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
