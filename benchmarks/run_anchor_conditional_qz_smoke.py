"""Construct q_Z(z|y) from several q_Y anchors and test real-target support."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=MAIN / "runs/anchor_conditional_qz_smoke")
    parser.add_argument("--anchors", type=int, default=8)
    parser.add_argument("--orbit-draws", type=int, default=256)
    parser.add_argument("--target-draws", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--reference", type=Path, default=SVI_REFERENCE,
                        help="portable physical-coordinate VariationalReference for q_Y")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(DRIVER_PATH.parent))
    vr = _load("svi_variational_reference_anchor", MAIN / "python/moasarc/variational_reference.py")
    driver = _load(DRIVER_PATH.stem, DRIVER_PATH)
    from moasarc.laps.psk_gamma import build_gamma_reference
    from moasarc.laps.structured import AnchorMixtureConditional, BlockLayout, StructuredReference
    from moasarc.parallel import ProcessPoolProblem

    q_y_physical = vr.VariationalReference.load(args.reference)
    q_y = q_y_physical.optimizer_space(log_indices=(4, 5))
    # Anchor the actual normalized q_Y, including its safety tail.  Otherwise
    # q_Z would be conditioned only on the core while q_Y explicitly samples
    # broad points elsewhere.
    rng = np.random.default_rng(args.seed)
    physical = q_y_physical.sample(args.anchors, rng)
    anchors = physical.copy()
    anchors[:, (4, 5)] = np.log(anchors[:, (4, 5)])
    galaxy = driver.build_galaxy()
    densities = []
    retained = []
    for index, (y_opt, y_phys) in enumerate(zip(anchors, physical)):
        fixed = {name: float(value) for name, value in zip(driver.NON_ORBITAL_NAMES, y_phys)}
        reference, info = build_gamma_reference(
            fixed=fixed, context=driver._reference_context(), galaxy_provider=galaxy,
            non_orbital_anchor=y_opt, non_orbital_jitter=np.full(9, 1e-5),
            n=args.orbit_draws, n_lc_samples=2, rng=args.seed + index,
            orbit_screen=driver._orbit_screen(fixed, galaxy), orbit_bandwidth=0.25,
        )
        densities.append(reference.conditional.density)
        retained.append({"anchor": index, "screen_retained": int(info["screen_retained"]), "screen_proposed": int(info["screen_proposed"])})
    scale = np.maximum(np.std(anchors, axis=0), np.array([1e-3, 1e-2, 1e-3, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3]))
    conditional = AnchorMixtureConditional(anchors, densities, bandwidth=scale)
    reference = StructuredReference(BlockLayout(range(9), range(9, 14)), q_y, conditional)
    pool = ProcessPoolProblem(driver.build_gamma_model, n_workers=args.workers, worker_cpu_count=1).warmup()
    try:
        draws = reference.sample(args.target_draws, rng=rng)
        target = np.asarray(pool.log_prob_batch(draws.tolist()), dtype=float)
    finally:
        pool.shutdown()
    summary = {
        "status": "complete", "q_y_reference": str(args.reference), "anchors": args.anchors, "orbit_draws": args.orbit_draws,
        "target_draws": args.target_draws, "finite_target_fraction": float(np.isfinite(target).mean()),
        "anchor_orbit_screen": retained,
    }
    np.savez_compressed(args.output / "anchor_qz_samples.npz", anchors=anchors, draws=draws, target=target)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
