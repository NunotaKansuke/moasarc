"""Run the fast Roman Kepler event with an emcee ensemble and gapmoe prior.

Smoke and production modes intentionally construct the identical posterior.
Production checks convergence every 100 steps and stops when every parameter
has at least 50 integrated autocorrelation times of history and tau changes by
less than one percent.  The absolute maximum is 10,000 steps.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import time

import emcee
import numpy as np

import moasarc
from moasarc.priors import Flat, LogFlat, Uniform


REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests/data/roman_fast_binary_gulls"
PHOTOMETRY = FIXTURE / "roman_fast_binary_candidate/roman_fast_binary_candidate_0_0_9007.det.lc"
EPHEMERIS = FIXTURE / "roman_l2_vbm_matched_ephemeris.csv"
HISTOGRAM = REPO / "runs/roman_gapmoe_prerun_20260720/roman_fast"
RA_DEG = 267.3428728814
DEC_DEG = -29.9132437429
L_DEG = -0.41321835002696616
B_DEG = -1.2046672000518088
BANDS = ("F146", "F087", "F213")
GAPMOE_BANDS = ("F146mag", "F087mag", "F213mag")
# GULLS catalogue columns are F087, F146, F213 even though the simulated
# observatory order below is F146, F087, F213.
SOURCE_MAG = {"F146": 22.8908, "F087": 26.2683, "F213": 21.3381}
SOURCE_FRACTION = {"F146": 0.864802, "F087": 1.21192, "F213": 0.678789}
LIMB_DARKENING = {"F146": 0.407200474, "F087": 0.511650621, "F213": 0.321603086}
# Catalogue star 1162 has these extinctions at its own DS=8.9893 kpc.  The
# other two bands reproduce the exact genstars EXTLAW=1 branch used at l<0,
# b<0; do not substitute one power law across the 1-micron join.
SOURCE_DISTANCE_KPC = 8.9893
SOURCE_EXTINCTION = {
    "F146mag": 1.6,
    "F087mag": 3.908447788061088,
    "F213mag": 0.7556383812465076,
}


def _red_clump_extinction(source_extinction):
    """Undo genstars' distance-dependent dust fraction at the source DS."""

    dm_rc = 14.3955 - 0.0239 * L_DEG + 0.0122 * abs(B_DEG) + 0.128
    rc_distance_pc = 10.0 ** (0.2 * dm_rc) * 10.0
    dust_scale_pc = 164.0 / (
        abs(math.sin(math.radians(B_DEG))) + 1.0e-4
    )
    source_distance_pc = SOURCE_DISTANCE_KPC * 1000.0
    source_to_rc = (
        (1.0 - math.exp(-source_distance_pc / dust_scale_pc))
        / (1.0 - math.exp(-rc_distance_pc / dust_scale_pc))
    )
    return {
        band: extinction / source_to_rc
        for band, extinction in source_extinction.items()
    }


# gapmoe expects extinction at the red-clump reference distance, not the
# extinction already accumulated to this particular catalogue star.
EXTINCTION_RC = _red_clump_extinction(SOURCE_EXTINCTION)
THETA_STAR_MAS = 0.000252352244
T0 = 11662.0
A_MIN_AU = 0.01
A_MAX_AU = 100.0
RHO_MIN = 1.0e-4
RHO_MAX = 1.0e-2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RevisedKeplerGalaxyPrior:
    """Add a proper log-uniform prior on derived physical semimajor axis."""

    def __init__(self, provider, *, a_min=A_MIN_AU, a_max=A_MAX_AU):
        import jax.numpy as jnp

        self.provider = provider
        self.a_min = float(a_min)
        self.a_max = float(a_max)
        self.jnp = jnp

    @property
    def names(self):
        return self.provider.names

    @property
    def integration_samples(self):
        return self.provider.integration_samples

    @property
    def direction_samples(self):
        return self.provider.direction_samples

    def _orbital_log_prior(self, theta, context):
        a = self.provider.to_derived(theta, context=context)["orbital_radi"]
        valid = (a >= self.a_min) & (a <= self.a_max) & self.jnp.isfinite(a)
        logp = -self.jnp.log(a) - self.jnp.log(self.jnp.log(self.a_max / self.a_min))
        return self.jnp.where(valid, logp, -self.jnp.inf)

    def log_density(self, theta, *, context=None, magnitudes=None):
        return self.provider.log_density(theta, context=context, magnitudes=magnitudes) + self._orbital_log_prior(theta, context)

    def log_joint_density(self, theta, *, magnitudes, context=None):
        return self.provider.log_joint_density(
            theta, magnitudes=magnitudes, context=context
        ) + self._orbital_log_prior(theta, context)

    def is_valid(self, theta, *, context=None):
        a = self.provider.to_derived(theta, context=context)["orbital_radi"]
        return self.provider.is_valid(theta, context=context) & (a >= self.a_min) & (a <= self.a_max)

    def to_physical(self, theta, *, context=None):
        return self.provider.to_physical(theta, context=context)

    def to_derived(self, theta, *, context=None):
        return self.provider.to_derived(theta, context=context)

    def sample_physical(
        self, theta, *, context=None, magnitudes=None, joint=False, rng=None,
    ):
        return self.provider.sample_physical(
            theta, context=context, magnitudes=magnitudes, joint=joint, rng=rng
        )


def build_gapmoe(*, revised_physical_prior=True, include_event_rate=True):
    import gapmoe

    backend = gapmoe.Histogram.open(HISTOGRAM)
    source = gapmoe.Isochrone(
        reference_band="F146mag",
        color_bands=("F087mag", "F213mag"),
    )
    provider = gapmoe.Model(
        gapmoe.ParamType(
            lens="binary", parallax=True, orbital_motion="kepler"
        ),
        l=L_DEG,
        b=B_DEG,
        source=source,
        extinction=EXTINCTION_RC,
        backend=backend,
        include_event_rate=include_event_rate,
        integration_samples=32,
        direction_samples=16,
        seed=20260720,
    )
    return RevisedKeplerGalaxyPrior(provider) if revised_physical_prior else provider


def build_model(engine="lcbinint", use_limb_darkening=True, tolerance=1.0e-3,
                revised_physical_prior=True, include_event_rate=True):
    import gapmoe
    import jax.numpy as jnp

    raw = np.loadtxt(PHOTOMETRY, comments="#")
    ephemeris = np.loadtxt(EPHEMERIS, delimiter=",", comments="#")
    event = moasarc.Event(
        "roman-fast-gapmoe", sky=moasarc.SkyCoord(RA_DEG, DEC_DEG)
    )
    for observatory, band in enumerate(BANDS):
        selected = raw[:, 5] == observatory
        data_options = {
            "name": band,
            "site": moasarc.Site("space", ephemeris),
        }
        if use_limb_darkening:
            data_options["limb_darkening"] = moasarc.LimbDarkening.linear(
                LIMB_DARKENING[band]
            )
        event.add(moasarc.LightCurveData(
            raw[selected, 10] - 2450000.0,
            raw[selected, 1],
            raw[selected, 2],
            **data_options,
        ))

    model = moasarc.Model(
        engine,
        event=event,
        physics=moasarc.Microlensing(
            parallax=True, orbital_motion="kepler", t_ref=T0
        ),
        numerics=moasarc.Numerics(tol=tolerance),
    )
    model.likelihood("gaussian", flux="marginalize")
    # Do not impose arbitrary light-curve-coordinate boxes.  In particular,
    # a box in projected Kepler coordinates induces rho/piE-dependent orbital
    # volume after the physical pullback.  Positivity is a coordinate domain,
    # not a finite prior bound; lom_ar > 1/2 is the bound-orbit condition.
    priors = [
        ("t0", Flat()), ("u0", Flat()), ("tE", Flat()),
        ("alpha", Flat()),
        ("rho", Uniform(RHO_MIN, RHO_MAX) if revised_physical_prior else LogFlat()),
        ("s", LogFlat()),
        ("q", LogFlat()), ("piEN", Flat()), ("piEE", Flat()),
        ("g1", Flat()), ("g2", Flat()), ("g3", Flat()),
        ("lom_szs", Flat()), ("lom_ar", Flat()),
    ]
    for name, prior in priors:
        model.param(name, prior)

    @model.guard
    def valid_kepler_domain(tE, lom_ar, **_):
        # This is the mathematical domain of a bound Kepler orbit, not an
        # inference box.  It prevents invalid orbital states reaching VBM.
        return tE > 0.0 and lom_ar > 0.5

    galaxy = build_gapmoe(
        revised_physical_prior=revised_physical_prior,
        include_event_rate=include_event_rate,
    )

    def source_relation(fluxes):
        source_flux = fluxes["F146"]["Fs"]
        # At fixed colour, angular radius scales as sqrt(flux). The 5% width
        # leaves the genulens isochrone/CMD and Galactic density to provide the
        # source-radius and distance information rather than fixing theta*.
        log_theta = (
            jnp.log(THETA_STAR_MAS)
            + 0.5 * jnp.log(source_flux / SOURCE_FRACTION["F146"])
        )
        magnitudes = {
            f"{band}mag": SOURCE_MAG[band]
            - 2.5 * jnp.log10(fluxes[band]["Fs"] / SOURCE_FRACTION[band])
            for band in BANDS
        }
        return log_theta, jnp.asarray(0.05), magnitudes

    model.source_physical_prior(
        galaxy,
        source_relation,
        context={"vEarth": gapmoe.calc_vEarth(2461662.0, RA_DEG, DEC_DEG)},
        names=galaxy.names,
        samples=16,
        seed=20260720,
        jit=True,
    )
    return model, galaxy


def build_worker_model():
    """Picklable factory for one independent native/JAX worker model."""
    return build_model()[0]


def build_worker_model_vbm_no_limb():
    """Picklable factory for the raw-uniform VBM comparison."""
    return build_model(engine="vbm", use_limb_darkening=False)[0]


def build_worker_model_lcbinint_no_limb():
    return build_model(engine="lcbinint", use_limb_darkening=False)[0]


def build_worker_model_vbm_limb():
    return build_model(engine="vbm", use_limb_darkening=True)[0]


def build_worker_model_configured(
    engine, use_limb_darkening, tolerance, revised_physical_prior=True,
    include_event_rate=True,
):
    """Picklable configurable factory used by production process pools."""
    return build_model(
        engine=engine,
        use_limb_darkening=use_limb_darkening,
        tolerance=tolerance,
        revised_physical_prior=revised_physical_prior,
        include_event_rate=include_event_rate,
    )[0]


def initial_ensemble(model, seed: int = 20260720):
    # s and q are logarithmic.  rho is decoded/linear for the revised target.
    center = np.asarray([
        11662.0, 0.03, 30.0, 0.1832595714594046,
        0.0018, 0.19885085874516517,
        -6.907755278982137, 0.12, -0.08,
        0.000007030743672, -0.000004999275539,
        -0.004119826095, 0.26962203, 1.1061229,
    ])
    if model.transforms[4] == "log":
        center[4] = np.log(center[4])
    scales = np.asarray([
        1.0e-4, 5.0e-6, 1.0e-3, 5.0e-6, 1.0e-5, 1.0e-5, 1.0e-5,
        2.0e-5, 2.0e-5, 1.0e-7, 1.0e-7, 1.0e-7, 2.0e-5, 2.0e-5,
    ])
    rng = np.random.default_rng(seed)
    positions = center + rng.normal(size=(32, len(center))) * scales
    values = np.asarray(model.log_prob_batch(positions.tolist()))
    if not np.all(np.isfinite(values)):
        bad = np.where(~np.isfinite(values))[0].tolist()
        raise RuntimeError(f"non-finite initial walkers: {bad}")
    return positions, values


def _write_manifest(run_dir: Path, model, galaxy, args) -> None:
    payload = {
        "created_unix": time.time(),
        "mode": args.mode,
        "engine": args.engine,
        "absolute_magnification_tolerance": args.tol,
        "limb_darkening": not args.no_limb_darkening,
        "walkers": 32,
        "posterior_workers": args.workers,
        "worker_cpu_count": args.worker_cpu_count,
        "revised_physical_prior": args.revised_physical_prior,
        "include_event_rate": not args.no_event_rate,
        "physical_semimajor_axis_prior": (
            {"kind": "log_uniform", "a_min_au": A_MIN_AU, "a_max_au": A_MAX_AU}
            if args.revised_physical_prior else None
        ),
        "rho_prior": (
            {"kind": "uniform_physical", "rho_min": RHO_MIN, "rho_max": RHO_MAX}
            if args.revised_physical_prior else {"kind": "log_flat"}
        ),
        "dimensions": model.dimension,
        "max_steps": args.max_steps,
        "checkpoint_steps": 100,
        "tau_multiple": 50.0,
        "tau_relative_tolerance": 0.01,
        "photometry_rows": model.n_data,
        "param_names": model.param_names,
        "transforms": model.transforms,
        "gapmoe_names": list(galaxy.names),
        "gapmoe_integration_samples": galaxy.integration_samples,
        "gapmoe_direction_samples": galaxy.direction_samples,
        "theta_star_sobol_samples": 16,
        "light_curve_parameter_support": "unbounded; positive tE/rho/s/q; lom_ar>0.5 bound-orbit domain",
        "source_magnitude_zero_points": SOURCE_MAG,
        "source_extinction_at_catalogue_distance": SOURCE_EXTINCTION,
        "extinction_at_red_clump": EXTINCTION_RC,
        "histogram": str(HISTOGRAM),
        "histogram_sha256": {
            name: _sha256(HISTOGRAM / name)
            for name in (
                "manifest.json", "mass.dat", "rho.dat", "murel.dat",
                "source_evidence.npz",
            )
        },
        "ephemeris": str(EPHEMERIS),
        "ephemeris_sha256": _sha256(EPHEMERIS),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )


def run(args) -> int:
    run_dir = Path(args.output).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "progress.log"

    def log(message):
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        line = f"{stamp} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    started = time.perf_counter()
    log("phase=build_model status=started")
    model, galaxy = build_model(
        engine=args.engine,
        use_limb_darkening=not args.no_limb_darkening,
        tolerance=args.tol,
        revised_physical_prior=args.revised_physical_prior,
        include_event_rate=not args.no_event_rate,
    )
    _write_manifest(run_dir, model, galaxy, args)
    log(f"phase=build_model status=complete seconds={time.perf_counter()-started:.3f}")

    pool_started = time.perf_counter()
    worker_factory = functools.partial(
        build_worker_model_configured,
        args.engine,
        not args.no_limb_darkening,
        args.tol,
        args.revised_physical_prior,
        not args.no_event_rate,
    )
    posterior = moasarc.ProcessPoolProblem(
        worker_factory, n_workers=args.workers,
        worker_cpu_count=args.worker_cpu_count,
    ).warmup()
    log(
        f"phase=worker_pool status=complete workers={args.workers} "
        f"seconds={time.perf_counter()-pool_started:.3f}"
    )

    initial_started = time.perf_counter()
    positions, probabilities = initial_ensemble(posterior)
    log(
        "phase=initial status=complete "
        f"seconds={time.perf_counter()-initial_started:.3f} "
        f"logp_min={probabilities.min():.9g} logp_max={probabilities.max():.9g}"
    )

    backend_path = run_dir / "chain.h5"
    if backend_path.exists():
        raise FileExistsError(backend_path)
    backend = emcee.backends.HDFBackend(backend_path)
    backend.reset(32, model.dimension)
    sampler = emcee.EnsembleSampler(
        32, model.dimension, posterior.log_prob_batch, backend=backend, vectorize=True
    )

    max_steps = args.steps if args.mode == "smoke" else args.max_steps
    old_tau = np.full(model.dimension, np.inf)
    converged = False
    sample_started = time.perf_counter()
    state = positions
    for state in sampler.sample(state, iterations=max_steps, progress=False):
        iteration = sampler.iteration
        should_report = iteration % args.checkpoint == 0 or iteration == max_steps
        if not should_report:
            continue
        elapsed = time.perf_counter() - sample_started
        message = (
            f"phase=sample step={iteration} max_steps={max_steps} "
            f"seconds={elapsed:.3f} seconds_per_step={elapsed/iteration:.6f} "
            f"acceptance={np.mean(sampler.acceptance_fraction):.6f}"
        )
        if args.mode == "long" and iteration >= args.checkpoint:
            tau = sampler.get_autocorr_time(tol=0, quiet=True)
            finite_tau = np.all(np.isfinite(tau) & (tau > 0.0))
            stable = finite_tau and np.all(np.abs(old_tau - tau) / tau < 0.01)
            enough = finite_tau and iteration >= 50.0 * np.max(tau)
            message += (
                f" tau_max={np.max(tau):.6f} tau_min={np.min(tau):.6f} "
                f"length_over_tau_min={iteration/np.max(tau):.6f} "
                f"tau_stable={int(stable)} enough_50tau={int(enough)}"
            )
            converged = bool(stable and enough)
            old_tau = tau
        log(message)
        if converged:
            break

    elapsed = time.perf_counter() - sample_started
    tau = sampler.get_autocorr_time(tol=0, quiet=True)
    finite_tau = np.isfinite(tau) & (tau > 0.0)
    tau_values = [float(value) if keep else None for value, keep in zip(tau, finite_tau)]
    tau_max = float(np.max(tau)) if np.all(finite_tau) else None
    summary = {
        "status": (
            "converged" if converged
            else "smoke_complete" if args.mode == "smoke"
            else "max_steps"
        ),
        "mode": args.mode,
        "steps": int(sampler.iteration),
        "walkers": 32,
        "seconds": elapsed,
        "seconds_per_step": elapsed / sampler.iteration,
        "acceptance_fraction": float(np.mean(sampler.acceptance_fraction)),
        "tau": tau_values,
        "tau_max": tau_max,
        "length_over_tau_max": (
            float(sampler.iteration / tau_max) if tau_max is not None else None
        ),
        "effective_samples": [
            float(sampler.iteration * 32.0 / value) if keep else None
            for value, keep in zip(tau, finite_tau)
        ],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    log(
        f"phase=complete status={summary['status']} steps={sampler.iteration} "
        f"seconds={elapsed:.3f} tau_max={tau_max}"
    )
    posterior.shutdown()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "long"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--checkpoint", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--worker-cpu-count", type=int, default=1,
        help="CPU affinity width for each JAX/native posterior worker",
    )
    parser.add_argument("--engine", choices=("lcbinint", "vbm"), default="lcbinint")
    parser.add_argument("--tol", type=float, default=1.0e-3)
    parser.add_argument("--no-limb-darkening", action="store_true")
    parser.add_argument("--legacy-physical-prior", action="store_false", dest="revised_physical_prior")
    parser.set_defaults(revised_physical_prior=True)
    parser.add_argument("--no-event-rate", action="store_true")
    args = parser.parse_args()
    if (
        args.steps < 1 or args.max_steps < 1 or args.checkpoint < 1
        or args.workers < 1 or args.worker_cpu_count < 1
        or not np.isfinite(args.tol) or args.tol <= 0.0
    ):
        parser.error("step counts must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
