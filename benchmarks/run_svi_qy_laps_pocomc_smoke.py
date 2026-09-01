"""Run the real PSK gamma LAPS bridge with the SVI-built q_Y component.

This is deliberately a small independent benchmark.  It does not replace the
production driver: it imports that driver's exact model/galaxy/orbit setup and
only swaps the nine-dimensional light-curve factor of q0.
"""
import argparse
import importlib.util
import sys
from pathlib import Path


MAIN = Path("/rogue1_8/nunota/moasarc")
LAPS = Path("/rogue1_8/nunota/moasarc-laps")
REFERENCE = MAIN / "runs/microlux_numpyro_svi_profiled_stratified/svi_safe_qy_reference.npz"
DRIVER = LAPS / "benchmarks/run_roman_caustic_physical_psk_gamma_production.py"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # ProcessPoolProblem uses spawn and pickles the production factory by its
    # module name, so the dynamically loaded driver must be import-resolvable.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=MAIN / "runs/svi_qy_laps_pocomc_smoke")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-active", type=int, default=32)
    parser.add_argument("--n-effective", type=int, default=64)
    parser.add_argument("--n-total", type=int, default=128)
    parser.add_argument("--sample", choices=("tpcn", "rwm"), default="tpcn")
    parser.add_argument("--n-steps", type=int)
    parser.add_argument("--n-max-steps", type=int)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--joint-reference", type=Path,
                        help="saved exact-target variational joint q0; bypasses qY/qZ construction")
    parser.add_argument("--tempered-reference", action="store_true",
                        help="load a TemperedVariationalMixtureReference instead of one SVI component")
    parser.add_argument("--conditional-posterior", type=Path,
                        help="oracle control: fit q_Z(z|y) from a production posterior.npz")
    parser.add_argument("--conditional-mixture-posterior", type=Path,
                        help="oracle calibration: retain SVI qY but fit a local Gaussian-mixture q_Z(z|y)")
    parser.add_argument("--mixture-posterior", type=Path,
                        help="oracle control: fit a conditional Gaussian-mixture q_Y q_Z(z|y)")
    parser.add_argument("--mixture-bandwidth", type=float, default=0.8)
    parser.add_argument("--mixture-components", type=int, default=128)
    parser.add_argument("--anchor-qz", action="store_true",
                        help="construct q_Z(z|y) with LAPS orbit screens at local SVI qY anchors")
    parser.add_argument("--anchors", type=int, default=4)
    parser.add_argument("--orbit-draws", type=int, default=192)
    args = parser.parse_args()

    sys.path.insert(0, str(DRIVER.parent))
    vr = load_module("svi_variational_reference", MAIN / "python/moasarc/variational_reference.py")
    reference_type = vr.TemperedVariationalMixtureReference if args.tempered_reference else vr.VariationalReference
    q_y = reference_type.load(args.reference).optimizer_space(log_indices=(4, 5))
    driver = load_module(DRIVER.stem, DRIVER)
    # Keep the production driver unmodified while exposing pocoMC move choices
    # for this independent benchmark.
    import pocomc
    sampler_factory = pocomc.Sampler
    def configured_sampler(*positional, **keyword):
        keyword["sample"] = args.sample
        if args.n_steps is not None:
            keyword["n_steps"] = args.n_steps
        if args.n_max_steps is not None:
            keyword["n_max_steps"] = args.n_max_steps
        return sampler_factory(*positional, **keyword)
    pocomc.Sampler = configured_sampler
    original = driver._build_reference

    def build_reference_with_svi(truth, seed, galaxy):
        reference, info = original(truth, seed, galaxy)
        reference.lc_reference = q_y
        return reference, {**info, "lc_reference": "tempered_microlux_svi_qy" if args.tempered_reference else "microlux_numpyro_svi_safe_qy"}

    if args.joint_reference:
        joint = vr.GaussianMixtureJointReference.load(args.joint_reference)

        def build_reference_with_joint_variational(truth, seed, galaxy):
            from moasarc.laps.structured import BlockLayout, StructuredReference
            return StructuredReference(BlockLayout(range(9), range(9, 14)), joint.marginal, joint.conditional), {
                "acceptance": 1.0, "screen_retained": len(joint.conditional.weights),
                "screen_proposed": len(joint.conditional.weights), "orbit_bandwidth": 0.0,
                "lc_reference": "exact_target_variational_joint", "conditional": "joint_gaussian_mixture",
            }

        driver._build_reference = build_reference_with_joint_variational
    elif args.anchor_qz:
        if args.tempered_reference:
            raise ValueError("--anchor-qz currently requires a single VariationalReference core")
        physical_qy = q_y.physical_reference

        def build_reference_with_anchor_conditional(truth, seed, galaxy):
            import numpy as np
            from moasarc.laps.psk_gamma import build_gamma_reference
            from moasarc.laps.structured import AnchorMixtureConditional, BlockLayout, StructuredReference
            rng = np.random.default_rng(seed)
            # Draw anchors from the *actual* q_Y mixture, including its
            # Student-t safety component.  Drawing only from the Gaussian
            # core silently leaves the PSK conditional undefined precisely
            # where the broad q_Y tail is meant to provide coverage.
            physical = physical_qy.sample(args.anchors, rng)
            anchors = physical.copy()
            anchors[:, (4, 5)] = np.log(anchors[:, (4, 5)])
            densities = []
            retained = 0
            proposed = 0
            for index, (y_opt, y_phys) in enumerate(zip(anchors, physical)):
                fixed = {name: float(value) for name, value in zip(driver.NON_ORBITAL_NAMES, y_phys)}
                orbit_reference, info = build_gamma_reference(
                    fixed=fixed, context=driver._reference_context(), galaxy_provider=galaxy,
                    non_orbital_anchor=y_opt, non_orbital_jitter=np.full(9, 1e-5),
                    n=args.orbit_draws, n_lc_samples=2, rng=seed + index,
                    orbit_screen=driver._orbit_screen(fixed, galaxy), orbit_bandwidth=0.25,
                )
                densities.append(orbit_reference.conditional.density)
                retained += int(info["screen_retained"])
                proposed += int(info["screen_proposed"])
            scale = np.maximum(np.std(anchors, axis=0), np.array([1e-3, 1e-2, 1e-3, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3]))
            conditional = AnchorMixtureConditional(anchors, densities, bandwidth=scale)
            reference = StructuredReference(BlockLayout(range(9), range(9, 14)), q_y, conditional)
            return reference, {
                "acceptance": retained / proposed if proposed else 0.0,
                "screen_retained": retained, "screen_proposed": proposed, "orbit_bandwidth": 0.25,
                "lc_reference": "variational_qy", "conditional": "laps_anchor_mixture_z_given_y",
            }

        driver._build_reference = build_reference_with_anchor_conditional
    elif args.mixture_posterior:
        posterior = __import__("numpy").load(args.mixture_posterior)
        weights = posterior["weights"].astype(float)
        mixture = vr.GaussianMixtureJointReference.fit(
            posterior["u_samples"], dim_y=9, weights=weights, components=args.mixture_components,
            bandwidth=args.mixture_bandwidth, seed=args.seed,
        )

        def build_reference_with_mixture(truth, seed, galaxy):
            from moasarc.laps.structured import BlockLayout, StructuredReference
            reference = StructuredReference(BlockLayout(range(9), range(9, 14)), mixture.marginal, mixture.conditional)
            return reference, {
                "acceptance": 1.0, "screen_retained": len(weights), "screen_proposed": len(weights),
                "orbit_bandwidth": 0.0, "lc_reference": "variational_mixture_qy", "conditional": "mixture_z_given_y",
            }

        driver._build_reference = build_reference_with_mixture
    elif args.conditional_mixture_posterior:
        posterior = __import__("numpy").load(args.conditional_mixture_posterior)
        weights = posterior["weights"].astype(float)
        mixture = vr.GaussianMixtureJointReference.fit(
            posterior["u_samples"], dim_y=9, weights=weights, components=args.mixture_components,
            bandwidth=args.mixture_bandwidth, seed=args.seed,
        )

        def build_reference_with_conditional_mixture(truth, seed, galaxy):
            from moasarc.laps.structured import BlockLayout, StructuredReference
            reference = StructuredReference(BlockLayout(range(9), range(9, 14)), q_y, mixture.conditional)
            return reference, {
                "acceptance": 1.0, "screen_retained": len(weights), "screen_proposed": len(weights),
                "orbit_bandwidth": args.mixture_bandwidth,
                "lc_reference": "tempered_variational_qy" if args.tempered_reference else "variational_qy",
                "conditional": "posterior_local_mixture_z_given_y",
            }

        driver._build_reference = build_reference_with_conditional_mixture
    elif args.conditional_posterior:
        posterior = __import__("numpy").load(args.conditional_posterior)
        weights = posterior["weights"].astype(float)
        conditional = vr.GaussianConditionalReference.fit(
            posterior["u_samples"], dim_y=9, weights=weights,
        )

        def build_reference_with_conditional(truth, seed, galaxy):
            from moasarc.laps.structured import BlockLayout, StructuredReference
            layout = BlockLayout(range(9), range(9, 14))
            reference = StructuredReference(layout, q_y, conditional)
            return reference, {
                "acceptance": 1.0, "screen_retained": len(weights),
                "screen_proposed": len(weights), "orbit_bandwidth": 0.0,
                "lc_reference": "tempered_variational_qy" if args.tempered_reference else "variational_qy", "conditional": "weighted_gaussian_z_given_y",
            }

        driver._build_reference = build_reference_with_conditional
    else:
        driver._build_reference = build_reference_with_svi
    driver.run(argparse.Namespace(
        output=str(args.output), n_active=args.n_active, n_effective=args.n_effective,
        n_total=args.n_total, n_evidence=0, workers=args.workers, worker_cpu_count=1,
        precondition=True, pytorch_threads=1, seed=args.seed, save_every=0,
        sample=args.sample, n_steps=args.n_steps, n_max_steps=args.n_max_steps,
    ))


if __name__ == "__main__":
    main()
