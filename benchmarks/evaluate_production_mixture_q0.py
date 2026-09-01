"""Evaluate target-side bridge ESS of conditional-mixture q0 bandwidths."""
from __future__ import annotations

import importlib.util
import argparse
import json
import sys
from pathlib import Path

import numpy as np


MAIN = Path("/rogue1_8/nunota/moasarc")
LAPS = Path("/rogue1_8/nunota/moasarc-laps")
POSTERIOR = LAPS / "runs/psk_gamma_production_20260723_final/posterior.npz"
DRIVER = LAPS / "benchmarks/run_roman_caustic_physical_psk_gamma_production.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--components", type=int, default=128)
    parser.add_argument("--bandwidths", default="0.08,0.12,0.2,0.35,0.5,0.8")
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--samples", type=Path,
                        help="optimizer-space samples npz (key 'samples'); defaults to production posterior control")
    parser.add_argument("--output", type=Path, default=MAIN / "runs/production_mixture_q0_bandwidth.json")
    args = parser.parse_args()
    sys.path.insert(0, str(DRIVER.parent))
    vr = load("variational_reference_q0_eval", MAIN / "python/moasarc/variational_reference.py")
    driver = load(DRIVER.stem, DRIVER)
    data = np.load(args.samples if args.samples else POSTERIOR)
    samples = data["samples"] if args.samples else data["u_samples"]
    weights = data["weights"].astype(float) if args.samples is None and "weights" in data else np.full(len(samples), 1.0 / len(samples))
    weights /= weights.sum()
    from moasarc.parallel import ProcessPoolProblem
    pool = ProcessPoolProblem(driver.build_gamma_model, n_workers=8, worker_cpu_count=1).warmup()
    rows = []
    try:
        for bandwidth in (float(value) for value in args.bandwidths.split(",")):
            q0 = vr.GaussianMixtureJointReference.fit(samples, dim_y=9, weights=weights, components=args.components, bandwidth=bandwidth, seed=31)
            draws = q0.sample(args.draws, np.random.default_rng(42))
            log_q = q0.log_prob(draws)
            log_target = np.asarray(pool.log_prob_batch(draws.tolist()), dtype=float)
            finite = np.isfinite(log_target)
            bridge = log_target[finite] - log_q[finite]
            normalized = np.exp(bridge - bridge.max())
            normalized /= normalized.sum()
            rows.append({"components": args.components, "bandwidth": bandwidth, "finite_fraction": float(finite.mean()), "bridge_ess": float(1.0 / np.sum(normalized**2)), "bridge_sd": float(bridge.std())})
    finally:
        pool.shutdown()
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
