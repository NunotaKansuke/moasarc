"""Exact-target, best-fit-started variational pre-run for the PSK fixture.

This is deliberately *not* the differentiable microlux surrogate.  The
``lcbinint`` likelihood is evaluated through the normal batched production
worker pool, so the fitted density sees the same target that pocoMC sees.

The initial density is constructed from one optimizer-space best-fit point:
the light-curve block gets a finite-difference local curvature in stable
``(t0, log tE, u0, log rho, log q, log s, alpha, piEN, piEE)`` coordinates and
the gamma block is completed by the existing H3 conditional-orbit builder at
that same point.  The subsequent updates are an adaptive-temperature
population/black-box VI scheme.  At temperature beta it fits the normalized
joint density proportional to ``q_base(u)**(1-beta) target(u)**beta``.  This
is important: unlike the older refinement benchmark, beta is global and never
restarts from zero after a variational update.

The production posterior option is a fixture benchmark convenience for reading
an already-known best-fit.  Real callers pass ``--bestfit`` (a 14-vector in
the production optimizer coordinate system); no posterior samples are used in
that path.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


MAIN = Path("/rogue1_8/nunota/moasarc")
LAPS = Path("/rogue1_8/nunota/moasarc-laps")
DRIVER_PATH = LAPS / "benchmarks/run_roman_caustic_physical_psk_gamma_production.py"
POSTERIOR = LAPS / "runs/psk_gamma_production_20260723_final/posterior.npz"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _MixtureReference:
    """Normalized defensive mixture used while annealing population VI."""

    def __init__(self, references, weights):
        self.references = tuple(references)
        self.weights = np.asarray(weights, dtype=float)
        self.weights /= self.weights.sum()
        self.dim = self.dimension = self.references[0].dim

    def sample(self, n, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        choice = rng.choice(len(self.references), size=int(n), p=self.weights)
        value = np.empty((int(n), self.dim))
        for index, reference in enumerate(self.references):
            mask = choice == index
            if np.any(mask):
                value[mask] = reference.sample(int(mask.sum()), rng=rng)
        return value

    def log_prob(self, u):
        rows = np.atleast_2d(np.asarray(u, dtype=float))
        terms = np.stack([np.log(w) + np.asarray(q.log_prob(rows), float)
                          for q, w in zip(self.references, self.weights)])
        maximum = terms.max(axis=0)
        value = maximum + np.log(np.exp(terms - maximum).sum(axis=0))
        return float(value[0]) if np.asarray(u).ndim == 1 else value


def _bestfit(path):
    if path is not None:
        value = np.asarray(np.load(path), dtype=float).reshape(-1)
        if value.shape != (14,):
            raise ValueError("--bestfit must contain exactly 14 optimizer-space values")
        return value, {"source": str(path)}
    posterior = np.load(POSTERIOR)
    score = posterior["bridge_log_prob"] + posterior["reference_log_prob"]
    index = int(np.argmax(score))
    return np.asarray(posterior["u_samples"][index], float), {
        "source": "production-posterior MAP (benchmark convenience)", "index": index,
    }


def build_lightcurve_slice_model_at_bestfit():
    """Picklable exact-lc factory with the gamma block fixed at ``--bestfit``.

    Spawned workers obtain the tiny immutable vector from an environment path;
    this avoids closing over runtime state while keeping every likelihood call
    inside the established ProcessPoolProblem implementation.
    """
    import moasarc
    driver = _load("exact_target_smc_driver_worker", DRIVER_PATH)
    u = np.asarray(np.load(os.environ["MOASARC_EXACT_SVI_BESTFIT"]), float)
    theta = u.copy(); theta[(4, 5)] = np.exp(theta[(4, 5)])
    model = moasarc.Model(driver.ENGINE, event=driver._event(), physics=moasarc.Microlensing(
        parallax=True, orbital_motion="kepler", t_ref=driver._truth()["t0"],
    ))
    model.likelihood("gaussian", flux="marginalize")
    for name in driver.NON_ORBITAL_NAMES:
        model.param(name, driver._NON_ORBITAL_BOX[name](driver._truth()))
    for index, name in enumerate(driver.DEFAULT_GAMMA_TARGETS, start=9):
        model.fixed(name, float(theta[index]))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=MAIN / "runs/exact_target_variational_smc")
    parser.add_argument("--bestfit", type=Path,
                        help=".npy 14D production-optimizer best-fit; avoids all posterior input")
    parser.add_argument("--initial-svi", type=Path,
                        help="high-order microlux SVI npz (key samples) used as the normalized q_base")
    parser.add_argument("--initial-bandwidth", type=float, default=0.02)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--orbit-draws", type=int, default=768)
    parser.add_argument("--components", type=int, default=96)
    parser.add_argument("--bandwidth", type=float, default=0.16)
    parser.add_argument("--explore-fraction", type=float, default=0.05)
    parser.add_argument("--ess-fraction", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=20260724)
    args = parser.parse_args()
    if not 0 < args.ess_fraction < 1 or not 0 <= args.explore_fraction < 1:
        raise ValueError("invalid ESS/exploration fraction")
    args.output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(DRIVER_PATH.parent))
    vr = _load("exact_target_variational_reference", MAIN / "python/moasarc/variational_reference.py")
    # This local-curvature helper is coordinate agnostic and batches its full
    # finite-difference stencil, exactly what the expensive caustic model needs.
    local = _load("exact_target_local_curvature", MAIN / "python/moasarc/laps.py")
    driver = _load(DRIVER_PATH.stem, DRIVER_PATH)
    u0, bestfit_info = _bestfit(args.bestfit)
    np.save(args.output / "bestfit_optimizer.npy", u0)
    os.environ["MOASARC_EXACT_SVI_BESTFIT"] = str(args.output / "bestfit_optimizer.npy")
    y0 = u0[:9].copy(); y0[[4, 5]] = np.exp(y0[[4, 5]])
    latent_y0 = vr.VariationalReference.to_latent(y0)
    rng = np.random.default_rng(args.seed)

    # The curvature is for the exact light curve at the supplied gamma point.
    # It supplies a local *proposal* scale only; the full target below retains
    # source/CMD/Galactic terms and is what the VI update fits.
    from moasarc.parallel import ProcessPoolProblem
    from moasarc.laps.structured import BlockLayout, StructuredReference
    if args.initial_svi:
        svi_samples = np.asarray(np.load(args.initial_svi)["samples"], float)
        q_base_joint = vr.GaussianMixtureJointReference.fit(
            svi_samples, dim_y=9, components=args.components,
            bandwidth=args.initial_bandwidth, seed=args.seed,
        )
        q_base = StructuredReference(BlockLayout(range(9), range(9, 14)),
                                     q_base_joint.marginal, q_base_joint.conditional)
        base_chi2, orbit_info = None, {"source": "microlux_high_order_svi", "samples": str(args.initial_svi)}
    else:
        from moasarc.laps.psk_gamma import build_gamma_reference
        lc_pool = ProcessPoolProblem(build_lightcurve_slice_model_at_bestfit, n_workers=args.workers,
                                     worker_cpu_count=1).warmup()
        try:
            def chi2_latent(z):
                z = np.atleast_2d(np.asarray(z, float))
                physical = vr.VariationalReference.to_physical(z)
                lp = np.asarray(lc_pool.log_prob_batch(physical.tolist()), float)
                value = np.full(len(z), np.inf)
                good = np.isfinite(lp)
                value[good] = -2.0 * lp[good]
                return float(value[0]) if np.asarray(z).ndim == 1 else value
            base_chi2 = float(chi2_latent(latent_y0))
            factor = local._local_whitening(chi2_latent, latent_y0, base_chi2, 1e-5)
        finally:
            lc_pool.shutdown()
        q_y = vr.VariationalReference(latent_y0, factor, tail_fraction=0.04,
                                       tail_scale=3.0, tail_df=5.0).optimizer_space(log_indices=(4, 5))
        galaxy = driver.build_galaxy()
        fixed = dict(zip(driver.NON_ORBITAL_NAMES, y0))
        orbit, orbit_info = build_gamma_reference(
            fixed=fixed, context=driver._reference_context(),
            ds_lo_kpc=driver._DS_LO_KPC, ds_hi_kpc=driver._DS_HI_KPC,
            galaxy_provider=galaxy, non_orbital_anchor=u0[:9],
            non_orbital_jitter=np.maximum(np.sqrt(np.diag(factor @ factor.T)), 1e-7),
            n=args.orbit_draws, n_lc_samples=max(512, args.orbit_draws), rng=rng,
            orbit_screen=driver._orbit_screen(fixed, galaxy), orbit_bandwidth=driver.ORBIT_KERNEL_BANDWIDTH,
        )
        q_base = StructuredReference(BlockLayout(range(9), range(9, 14)), q_y, orbit.conditional)
    current = q_base
    diagnostics = []
    beta = 0.0
    final = None

    pool = ProcessPoolProblem(driver.build_gamma_model, n_workers=args.workers,
                              worker_cpu_count=1).warmup()
    try:
        for round_index in range(args.rounds):
            started = time.perf_counter()
            draws = current.sample(args.draws, rng=rng)
            log_current = np.asarray(current.log_prob(draws), float)
            log_base = np.asarray(q_base.log_prob(draws), float)
            log_target = np.asarray(pool.log_prob_batch(draws.tolist()), float)
            good = np.isfinite(log_current) & np.isfinite(log_base) & np.isfinite(log_target)
            if int(good.sum()) < max(8, args.components // 2):
                raise RuntimeError(f"only {int(good.sum())}/{args.draws} finite exact target evaluations")
            log_ratio = log_target[good] - log_base[good]

            def weights_at(candidate):
                log_pi = log_base[good] + candidate * log_ratio
                delta = log_pi - log_current[good]
                delta -= delta.max()
                weights = np.exp(delta); weights /= weights.sum()
                return weights, float(1.0 / np.sum(weights * weights))

            target_ess = args.ess_fraction * int(good.sum())
            trial_weights, trial_ess = weights_at(1.0)
            if trial_ess >= target_ess:
                next_beta = 1.0
            else:
                lo, hi = beta, 1.0
                for _ in range(48):
                    mid = (lo + hi) / 2
                    _, ess = weights_at(mid)
                    if ess >= target_ess:
                        lo = mid
                    else:
                        hi = mid
                next_beta = lo
            weights, ess = weights_at(next_beta)
            final = vr.GaussianMixtureJointReference.fit(
                draws[good], dim_y=9, weights=weights,
                components=min(args.components, int(good.sum())), bandwidth=args.bandwidth,
                seed=args.seed + round_index,
            )
            refined = StructuredReference(BlockLayout(range(9), range(9, 14)),
                                          final.marginal, final.conditional)
            current = _MixtureReference((refined, q_base),
                                        (1.0 - args.explore_fraction, args.explore_fraction))
            diagnostics.append({
                "round": round_index, "beta": next_beta, "draws": args.draws,
                "finite": int(good.sum()), "finite_fraction": float(good.mean()),
                "importance_ess": ess, "target_ess": target_ess,
                "full_target_ess": trial_ess,
                "mean_log_target": float(np.mean(log_target[good])),
                "seconds": time.perf_counter() - started,
            })
            np.savez_compressed(args.output / f"round_{round_index}.npz", draws=draws,
                                log_target=log_target, log_base=log_base,
                                log_current=log_current, weights=weights, beta=next_beta)
            beta = next_beta
            (args.output / "progress.json").write_text(json.dumps({"status": "running", "beta": beta,
                "bestfit": bestfit_info, "diagnostics": diagnostics}, indent=2) + "\n")
            if beta >= 1.0 - 1e-10:
                break
    finally:
        pool.shutdown()
    if final is None:
        raise RuntimeError("no variational update completed")
    final.save(args.output / "exact_target_joint_variational_reference.npz")
    (args.output / "summary.json").write_text(json.dumps({
        "status": "complete" if beta >= 1.0 - 1e-10 else "incomplete",
        "beta": beta, "bestfit": bestfit_info, "base_chi2": base_chi2,
        "orbit_info": orbit_info, "config": vars(args), "diagnostics": diagnostics,
    }, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
