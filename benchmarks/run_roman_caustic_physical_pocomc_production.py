"""Real pocoMC posterior run for the Roman planetary-caustic GULLS event.

Every free parameter has a plain ``Uniform``/``LogUniform`` box prior with the
default (identity/log) transform, so ``Model``'s optimizer-space density is
*flat inside the box* (see ``moasarc.laps.reference.IndependentPriorReference``
in the ``moasarc-laps`` worktree for the general proof): ``model.log_prob(u)
== log_likelihood(u) + const`` for every ``u`` inside the box, and ``-inf``
outside. Subtracting that one known constant turns ``model.log_prob_batch``
into the exact Gaussian log-likelihood pocoMC expects, with the box itself as
pocoMC's own ``prior``. This is "Method A: standard pocoMC directly from the
scientific prior" -- no LAPS reference-density machinery is needed for this
model, so this script has no dependency on the ``moasarc-laps`` worktree.

Wall-clock parallelism comes from ``ProcessPoolProblem`` (persistent worker
processes, one lcbinint ``LightCurve`` each); pocoMC's own batched likelihood
calls funnel straight into it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import moasarc
from moasarc.priors import LogUniform, Uniform

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests/data/roman_caustic_physical_gulls"
LIGHT_CURVE = FIXTURE / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc"
EPHEMERIS = FIXTURE.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv"
RA_DEG, DEC_DEG = 267.34689, -29.910865
BANDS = ("F146", "F087", "F213")
LIMB_DARKENING = (0.358, 0.486, 0.273)
ENGINE = "lcbinint"


def _truth():
    state = json.loads((FIXTURE / "physical_truth.json").read_text(encoding="utf-8"))[
        "vbm_binary_light_curve_kepler"
    ]
    values = dict(zip(state["parameter_order"], state["values"]))
    return {
        "t0": values["t0_reduced_jd"], "u0": values["u0"],
        "tE": np.exp(values["log_tE_days"]), "alpha": values["alpha_rad"],
        "rho": np.exp(values["log_rho"]), "s": np.exp(values["log_s"]),
        "q": np.exp(values["log_q"]), "piEN": values["piEN"],
        "piEE": values["piEE"], "g1": values["w1_per_day"],
        "g2": values["w2_per_day"], "g3": values["w3_per_day"],
        "lom_szs": values["sz_over_s"], "lom_ar": values["a_over_r"],
    }


def _prior_spec(truth):
    """Ordered ``(name, prior)`` pairs; ``_model``/workers register these 1:1."""
    return [
        ("t0", Uniform(truth["t0"] - .3, truth["t0"] + .3)),
        ("u0", Uniform(.02, .05)), ("tE", Uniform(22., 31.)),
        ("alpha", Uniform(-.10, .10)), ("rho", LogUniform(.0018, .0035)),
        ("s", LogUniform(.80, 1.05)), ("q", LogUniform(.0006, .0016)),
        ("piEN", Uniform(-.03, .18)), ("piEE", Uniform(-.15, .05)),
        ("g1", Uniform(.0002, .0015)), ("g2", Uniform(.0015, .0055)),
        ("g3", Uniform(-.0012, -.0003)), ("lom_szs", Uniform(.10, .60)),
        ("lom_ar", Uniform(.80, 1.15)),
    ]


def _u_space_bounds(prior_spec):
    """Optimizer-space ``(lower, upper)`` per coordinate: log() for LogUniform."""
    lowers, uppers, log_columns = [], [], []
    for name, prior in prior_spec:
        if isinstance(prior, LogUniform):
            lowers.append(np.log(prior.lower)); uppers.append(np.log(prior.upper))
            log_columns.append(True)
        elif isinstance(prior, Uniform):
            lowers.append(prior.lower); uppers.append(prior.upper)
            log_columns.append(False)
        else:
            raise ValueError(f"unsupported prior for {name!r}: {prior!r}")
    return np.asarray(lowers), np.asarray(uppers), log_columns


def _event(raw):
    ephemeris = np.loadtxt(EPHEMERIS, delimiter=",", comments="#")
    event = moasarc.Event(sky=moasarc.SkyCoord(RA_DEG, DEC_DEG))
    for observatory, (band, limb) in enumerate(zip(BANDS, LIMB_DARKENING)):
        mask = raw[:, 5] == observatory
        event.add(moasarc.LightCurveData(
            raw[mask, 10] - 2450000.0, raw[mask, 1], raw[mask, 2], name=band,
            site=moasarc.Site("space", ephemeris),
            limb_darkening=moasarc.LimbDarkening.linear(limb),
        ))
    return event


def build_model():
    """Picklable, argument-free factory: one full-light-curve model per worker."""
    raw = np.loadtxt(LIGHT_CURVE, comments="#")
    truth = _truth()
    event = _event(raw)
    model = moasarc.Model(ENGINE, event=event, physics=moasarc.Microlensing(
        parallax=True, orbital_motion="kepler", t_ref=truth["t0"],
    ))
    model.likelihood("gaussian", flux="fit")
    for name, prior in _prior_spec(truth):
        model.param(name, prior)
    return model


class BoxPrior:
    """pocoMC ``prior=`` protocol (``dim``, ``bounds``, ``rvs``, ``logpdf``)."""

    def __init__(self, lower, upper):
        self.dim = len(lower)
        self.bounds = np.stack([lower, upper], axis=1)
        self._lower = lower
        self._upper = upper
        self.log_prob_const = float(-np.sum(np.log(upper - lower)))

    def rvs(self, size=1, random_state=None):
        rng = np.random.default_rng(random_state)
        return rng.uniform(self._lower, self._upper, size=(int(size), self.dim))

    def logpdf(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        inside = np.all((u >= self._lower) & (u <= self._upper), axis=1)
        return np.where(inside, self.log_prob_const, -np.inf)


def build_likelihood(pool, log_prob_const):
    def log_likelihood(u):
        u = np.asarray(u, dtype=float)
        if u.ndim == 1:
            value = float(pool.log_prob(u.tolist()))
            return -np.inf if value == -np.inf else value - log_prob_const
        values = np.asarray(pool.log_prob_batch(u.tolist()), dtype=float)
        out = np.full(values.shape, -np.inf)
        finite = values > -np.inf
        out[finite] = values[finite] - log_prob_const
        return out

    return log_likelihood


def _physical_samples(u_samples, truth, log_columns):
    physical = np.array(u_samples, dtype=float, copy=True)
    for column, is_log in enumerate(log_columns):
        if is_log:
            physical[:, column] = np.exp(physical[:, column])
    return physical


def run(args) -> int:
    import pocomc

    run_dir = Path(args.output).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "progress.log"

    def log(message):
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        line = f"{stamp} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    log(f"phase=start args={vars(args)}")

    truth = _truth()
    prior_spec = _prior_spec(truth)
    lower, upper, log_columns = _u_space_bounds(prior_spec)
    param_names = [name for name, _ in prior_spec]

    manifest = {
        "created_unix": time.time(),
        "fixture": str(FIXTURE),
        "light_curve": str(LIGHT_CURVE),
        "light_curve_rows": int(np.loadtxt(LIGHT_CURVE, comments="#").shape[0]),
        "engine": ENGINE,
        "param_names": param_names,
        "log_columns": log_columns,
        "u_space_bounds": {
            name: [float(lower[i]), float(upper[i])]
            for i, name in enumerate(param_names)
        },
        "truth_physical": truth,
        "n_active": args.n_active,
        "n_effective": args.n_effective,
        "n_total": args.n_total,
        "n_evidence": args.n_evidence,
        "precondition": args.precondition,
        "n_workers": args.workers,
        "worker_cpu_count": args.worker_cpu_count,
        "random_state": args.seed,
        "save_every": args.save_every,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    log("phase=manifest status=complete")

    pool_started = time.perf_counter()
    pool = moasarc.ProcessPoolProblem(
        build_model, n_workers=args.workers, worker_cpu_count=args.worker_cpu_count,
    ).warmup()
    log(
        f"phase=worker_pool status=complete workers={args.workers} "
        f"worker_cpu_count={args.worker_cpu_count} "
        f"seconds={time.perf_counter() - pool_started:.3f}"
    )
    assert pool.param_names == param_names, (pool.param_names, param_names)

    prior = BoxPrior(lower, upper)
    likelihood = build_likelihood(pool, prior.log_prob_const)
    truth_u = [
        truth[name] if not log_columns[i] else np.log(truth[name])
        for i, name in enumerate(param_names)
    ]
    truth_loglike = likelihood(np.asarray(truth_u))
    log(f"phase=truth_check log_likelihood_at_truth={truth_loglike:.6f}")

    state_dir = run_dir / "pocomc_state"
    state_dir.mkdir(exist_ok=True)
    sampler = pocomc.Sampler(
        prior=prior,
        likelihood=likelihood,
        n_dim=prior.dim,
        n_active=args.n_active,
        n_effective=args.n_effective,
        vectorize=True,
        precondition=args.precondition,
        pytorch_threads=args.pytorch_threads,
        output_dir=str(state_dir),
        output_label="roman_caustic_physical",
        random_state=args.seed,
    )
    log(
        f"phase=sampler_init status=complete n_active={args.n_active} "
        f"n_effective={args.n_effective} precondition={args.precondition}"
    )

    sample_started = time.perf_counter()
    try:
        log(f"phase=run status=started n_total={args.n_total} n_evidence={args.n_evidence}")
        sampler.run(
            n_total=args.n_total, n_evidence=args.n_evidence, progress=True,
            save_every=args.save_every,
        )
        log(f"phase=run status=complete seconds={time.perf_counter() - sample_started:.3f}")

        samples, weights, logl, logp = sampler.posterior()
        logz, logz_err = sampler.evidence()
        normalized_weights = weights / weights.sum()
        ess = float(1.0 / np.sum(normalized_weights ** 2))

        physical = _physical_samples(samples, truth, log_columns)
        np.savez(
            run_dir / "posterior.npz",
            u_samples=samples, physical_samples=physical, weights=weights,
            log_likelihood=logl, log_prior=logp, param_names=np.asarray(param_names),
        )

        summary = {
            "status": "complete",
            "logz": float(logz),
            "logz_err": float(logz_err),
            "n_posterior_samples": int(samples.shape[0]),
            "effective_sample_size": ess,
            "seconds": time.perf_counter() - sample_started,
            "log_likelihood_at_truth": float(truth_loglike),
            "posterior_mean_physical": {
                name: float(np.average(physical[:, i], weights=normalized_weights))
                for i, name in enumerate(param_names)
            },
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        log(
            f"phase=complete status=complete logz={logz:.4f} logz_err={logz_err:.4f} "
            f"ess={ess:.1f} n_samples={samples.shape[0]}"
        )
    except Exception:
        log("phase=run status=failed")
        raise
    finally:
        pool.shutdown()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-active", type=int, default=256)
    parser.add_argument("--n-effective", type=int, default=512)
    parser.add_argument("--n-total", type=int, default=4096)
    parser.add_argument("--n-evidence", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--worker-cpu-count", type=int, default=1)
    parser.add_argument("--precondition", dest="precondition", action="store_true")
    parser.add_argument("--no-precondition", dest="precondition", action="store_false")
    parser.set_defaults(precondition=True)
    parser.add_argument("--pytorch-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument(
        "--save-every", type=int, default=None,
        help=(
            "pocoMC's own dill-based state checkpoint. Left disabled by "
            "default: it serializes the whole Sampler, including the "
            "closure-captured ProcessPoolProblem, whose Manager/Queue "
            "internals cannot be pickled outside spawn-inheritance."
        ),
    )
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
