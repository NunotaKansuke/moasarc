"""Population variational refinement of q0 using the real PSK target in batches.

Starting from the microlux-SVI q_Y plus the existing orbit completion, this
benchmark evaluates the exact production target on batched reference draws,
then fits a conditional Gaussian-mixture q_Y q_Z(z|y) to their self-normalized
importance weights.  It is an independent pre-run; the production driver is
only imported for its unchanged model and Galactic/orbit factories.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np


MAIN = Path("/rogue1_8/nunota/moasarc")
LAPS = Path("/rogue1_8/nunota/moasarc-laps")
DRIVER_PATH = LAPS / "benchmarks/run_roman_caustic_physical_psk_gamma_production.py"
SVI_REFERENCE = MAIN / "runs/microlux_numpyro_svi_profiled_stratified/svi_safe_qy_reference.npz"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class MixtureReference:
    """Finite mixture over full normalized LAPS references."""

    def __init__(self, references, weights):
        self.references = tuple(references)
        self.weights = np.asarray(weights, dtype=float)
        self.weights /= self.weights.sum()
        self.dim = int(self.references[0].dim)

    def sample(self, n, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        choice = rng.choice(len(self.references), size=int(n), p=self.weights)
        result = np.empty((int(n), self.dim))
        for index, reference in enumerate(self.references):
            mask = choice == index
            if np.any(mask):
                result[mask] = reference.sample(int(mask.sum()), rng=rng)
        return result

    def log_prob(self, u):
        rows = np.atleast_2d(np.asarray(u, dtype=float))
        pieces = np.stack([np.log(weight) + reference.log_prob(rows) for weight, reference in zip(self.weights, self.references)])
        maximum = pieces.max(axis=0)
        value = maximum + np.log(np.exp(pieces - maximum).sum(axis=0))
        return float(value[0]) if np.asarray(u).ndim == 1 else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=MAIN / "runs/full_target_variational_refinement")
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--components", type=int, default=128)
    parser.add_argument("--bandwidth", type=float, default=0.5)
    parser.add_argument("--explore-fraction", type=float, default=0.10)
    parser.add_argument("--ess-fraction", type=float, default=0.20,
                        help="minimum normalized ESS for each adaptive bridge increment")
    parser.add_argument("--seed", type=int, default=20260724)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(DRIVER_PATH.parent))
    vr = _load("svi_variational_reference_refine", MAIN / "python/moasarc/variational_reference.py")
    driver = _load(DRIVER_PATH.stem, DRIVER_PATH)
    q_y = vr.VariationalReference.load(SVI_REFERENCE).optimizer_space(log_indices=(4, 5))
    truth = driver._truth()
    initial_structured, initial_info = driver._build_reference(truth, args.seed, driver.build_galaxy())
    initial_structured.lc_reference = q_y
    reference = initial_structured
    rng = np.random.default_rng(args.seed)
    diagnostics = []
    final_mixture = None

    from moasarc.parallel import ProcessPoolProblem
    from moasarc.laps.structured import BlockLayout, StructuredReference
    pool = ProcessPoolProblem(driver.build_gamma_model, n_workers=args.workers, worker_cpu_count=1).warmup()
    try:
        for round_index in range(args.rounds):
            started = time.perf_counter()
            draws = reference.sample(args.draws, rng=rng)
            log_q = np.asarray(reference.log_prob(draws), dtype=float)
            log_target = np.asarray(pool.log_prob_batch(draws.tolist()), dtype=float)
            finite = np.isfinite(log_target) & np.isfinite(log_q)
            bridge = np.full(args.draws, -np.inf)
            bridge[finite] = log_target[finite] - log_q[finite]
            if not np.any(finite):
                raise RuntimeError("no finite production target evaluations under reference")
            bridge_finite = bridge[finite]
            maximum = bridge_finite.max()
            def normalized_weights(beta):
                raw = np.exp(beta * (bridge_finite - maximum))
                return raw / raw.sum()
            raw_weights = normalized_weights(1.0)
            raw_ess = float(1.0 / np.sum(raw_weights**2))
            target_ess = args.ess_fraction * len(bridge_finite)
            if raw_ess >= target_ess:
                beta = 1.0
            else:
                low, high = 0.0, 1.0
                for _ in range(48):
                    middle = (low + high) / 2
                    trial = normalized_weights(middle)
                    if 1.0 / np.sum(trial**2) >= target_ess:
                        low = middle
                    else:
                        high = middle
                beta = low
            weights = np.zeros(args.draws)
            weights[finite] = normalized_weights(beta)
            ess = float(1.0 / np.sum(weights[finite] ** 2))
            mixture = vr.GaussianMixtureJointReference.fit(
                draws[finite], dim_y=9, weights=weights[finite], components=args.components,
                bandwidth=args.bandwidth, seed=args.seed + round_index,
            )
            refined = StructuredReference(BlockLayout(range(9), range(9, 14)), mixture.marginal, mixture.conditional)
            final_mixture = mixture
            reference = MixtureReference((refined, initial_structured), (1.0 - args.explore_fraction, args.explore_fraction))
            diagnostics.append({
                "round": round_index, "draws": args.draws, "finite": int(finite.sum()),
                "finite_fraction": float(finite.mean()), "importance_ess": ess,
                "raw_importance_ess": raw_ess, "bridge_beta": beta,
                "bridge_mean": float(np.sum(weights[finite] * bridge[finite])),
                "bridge_sd": float(np.sqrt(np.sum(weights[finite] * (bridge[finite] - np.sum(weights[finite] * bridge[finite])) ** 2))),
                "seconds": time.perf_counter() - started,
            })
            np.savez_compressed(args.output / f"round_{round_index}.npz", draws=draws, log_target=log_target, log_q=log_q, weights=weights)
            (args.output / "progress.json").write_text(json.dumps({"status": "running", "diagnostics": diagnostics}, indent=2) + "\n")
    finally:
        pool.shutdown()
    if final_mixture is not None:
        final_mixture.save(args.output / "final_joint_variational_reference.npz")
    (args.output / "summary.json").write_text(json.dumps({
        "status": "complete", "initial_orbit_info": initial_info, "config": vars(args), "diagnostics": diagnostics,
    }, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
