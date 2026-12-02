"""Single-core matched photometric NUTS timing on a synthetic binary lens."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer import NUTS

import moasarc as m


def main():
    p = dict(t0=0.0, tE=1.0, u0=0.6, alpha=0.3, s=1.2, q=0.1, rho=0.005)
    parser = argparse.ArgumentParser()
    parser.add_argument("--caustic", action="store_true")
    parser.add_argument(
        "--write-native",
        type=Path,
        metavar="DIRECTORY",
        help="write the same synthetic data and a purecpp_nuts config, then exit",
    )
    args = parser.parse_args()
    if args.caustic:
        p.update(u0=0.1, alpha=0.6, s=1.05, rho=0.003)
    t = np.linspace(-1, 1, 1024)
    numerics = m.Numerics(tol=1e-5, reltol=1e-5)
    mag = np.asarray(m.magnification(t, p, engine="lcbinint", numerics=numerics))
    flux = 2 * mag + 0.3 + np.random.default_rng(41).normal(0, 0.03, len(t))
    if args.write_native:
        args.write_native.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.write_native / "I.flux",
            np.column_stack((t, flux, np.full_like(t, 0.03))),
        )
        config = [
            "data I I.flux",
            "t0 normal 0 .02",
            "tE normal 1 .002",
            f"u0 normal {p['u0']} .002",
        ]
        config.extend(f"{name} fixed {p[name]}" for name in ("rho", "q", "s", "alpha"))
        config.extend(
            [
                "engine lcbinint",
                "mu_rtol 1e-5",
                "threads 1",
                "whitening initial_diagonal",
                "max_depth 4",
            ]
        )
        (args.write_native / "event.cfg").write_text("\n".join(config) + "\n")
        return
    model = m.BayesModel(
        data=m.LightCurveData(t, flux, np.full(len(t), 0.03), name="I"),
        engine="lcbinint",
        numerics=numerics,
        microlensing=m.MicrolensModel(),
    )
    for k, v in p.items():
        if k != "t0":
            model.fixed(k, v)
    model.prior("t0", m.Normal(0.0, 0.02))
    model.photometry(reference="I")
    model.prior("Fs_I", m.LogNormal(2.0, 0.02))
    model.prior("Fb_I", m.Normal(0.3, 0.02))
    model.fixed("log_k_I", 0.0)
    model.likelihood("gaussian")
    start = perf_counter()
    c = model.prepare_cadence([dict(t0=-0.003), dict(t0=0.003)])
    prepare = perf_counter() - start
    z = jnp.asarray(c.full.initial_position)
    report = dict(exposures=len(t), nodes=len(c.bands[0].nodes), prepare_s=prepare)
    for name, fn in [("full", c.full.value_and_grad), ("approx", c.value_and_grad)]:
        jax.block_until_ready(fn(z))
        start = perf_counter()
        for i in range(50):
            jax.block_until_ready(fn(z))
        report[name + "_gradient_ms"] = (perf_counter() - start) * 20
    report["heldout_delta"] = [
        float(c.full.log_density(x) - c.log_density(x))
        for x in [c.full.encode(dict(t0=t0)) for t0 in (-0.005, -0.001, 0.001, 0.005)]
    ]
    opts = dict(
        step_size=0.00012 if args.caustic else 0.0004,
        adapt_step_size=False,
        adapt_mass_matrix=False,
        max_tree_depth=4,
    )
    w, n, seed = 8, 64, 36
    key, _ = jax.random.split(jax.random.PRNGKey(seed))
    kernel = NUTS(potential_fn=c.full.potential_fn, **opts)
    st = kernel.init(key, w, init_params=z)
    step = jax.jit(lambda s: kernel.sample(s, (), {}))
    times, steps, divergences = [], [], []
    for i in range(w + n):
        start = perf_counter()
        st = jax.block_until_ready(step(st))
        if i >= w:
            times.append(perf_counter() - start)
            steps.append(int(st.num_steps))
            divergences.append(bool(st.diverging))
    rows = c.sample(warmup=w, draws=n, seed=seed, **opts)
    report.update(
        full_step_ms=1000 * np.mean(times),
        corrected_step_ms=1000 * rows["wall_s"].mean(),
        full_steps=np.mean(steps),
        corrected_steps=rows["num_steps"].mean(),
        full_divergences=sum(divergences),
        corrected_divergences=int(rows["diverging"].sum()),
        correction_prob=rows["correction_prob"].mean(),
        moved=int(rows["moved"].sum()),
        full_evaluations=int(rows["full_evaluated"].sum()),
        accept_stat=rows["accept_stat"].mean(),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
