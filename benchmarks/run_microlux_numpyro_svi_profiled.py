"""Three-band profiled-flux microlux/NumPyro SVI for a light-curve q_Y.

This is deliberately an isolated benchmark: it fixes the orbital gamma terms to
zero, but uses the fixture's Earth+Roman-L2 observer ephemeris.  It is suitable
for checking whether the variational construction is numerically viable, not
for silently replacing the production Roman-L2/Kepler-orbit likelihood.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from functools import partial
from microlux.parallax import EarthOrbitalParallaxProjector, HeliocentricEphemeris, earth_orbital_parallax_offsets, get_earth_ephemeris
from microlux.trajectory_model import binary_mag_from_trajectory
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal
from numpyro.infer.initialization import init_to_value
from numpyro.optim import ClippedAdam


ROOT = Path("/rogue1_8/nunota/moasarc")
FIXTURE = ROOT / "tests/data/roman_caustic_physical_gulls"
POSTERIOR = Path("/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz")
STRATEGY = (30, 30, 60, 120, 240)
LIMB_DARKENING = (0.358, 0.486, 0.273)


def make_roman_l2_magnification(tref):
    """JAX magnification using Earth+Roman-L2 observer ephemerides.

    The fixture CSV is the spacecraft displacement from Earth's barycentre;
    adding it to microlux's heliocentric Earth table gives the actual observer
    path used by the Roman target rather than annual parallax alone.
    """
    rows = np.loadtxt(FIXTURE.parent / "roman_binary_orbit_gulls/roman_l2_ephemeris.csv", delimiter=",", comments="#")
    time = rows[:, 0]
    ra, dec, distance = np.deg2rad(rows[:, 1]), np.deg2rad(rows[:, 2]), rows[:, 3]
    l2 = distance[:, None] * np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    earth = get_earth_ephemeris()
    earth_time, earth_position = np.asarray(earth.t), np.asarray(earth.r)
    position = np.column_stack([np.interp(time, earth_time, earth_position[:, axis]) for axis in range(3)]) + l2
    velocity = np.gradient(position, time, axis=0)
    ephemeris = HeliocentricEphemeris(jnp.asarray(time), jnp.asarray(position), jnp.asarray(velocity))
    projector = EarthOrbitalParallaxProjector(ephemeris, 267.34689, -29.910865, tref)

    @partial(jax.jit, static_argnames=("default_strategy", "limb_darkening_coeff"))
    def magnification(t0, u0, tE, rho, q, s, alpha_deg, piEN, piEE, times,
                      tol=1e-3, retol=1e-4, default_strategy=STRATEGY, limb_darkening_coeff=None):
        alpha = alpha_deg * jnp.pi / 180.0
        dtau, dbeta = earth_orbital_parallax_offsets(times, piEN, piEE, projector)
        trajectory = ((times - t0) / tE + dtau + 1j * (u0 + dbeta)) * jnp.exp(1j * alpha)
        return binary_mag_from_trajectory(
            trajectory, rho, q, s, tol, retol, default_strategy=default_strategy,
            limb_darkening_coeff=limb_darkening_coeff,
        )
    return magnification


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/microlux_numpyro_svi_profiled")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--draws", type=int, default=6000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--init-scale", type=float, default=1e-5)
    parser.add_argument("--likelihood-beta", type=float, default=1.0,
                        help="tempering exponent for the profiled light-curve likelihood")
    parser.add_argument("--particles", type=int, default=2,
                        help="Monte Carlo particles per ELBO update")
    parser.add_argument("--points-per-band", default="128,64,64", help="stratified retained rows for F146,F087,F213")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0.0 < args.likelihood_beta <= 1.0:
        raise ValueError("--likelihood-beta must be in (0, 1]")
    if args.particles < 1:
        raise ValueError("--particles must be positive")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "progress.json").write_text(json.dumps({"status": "starting", "steps": args.steps}) + "\n")
    try:
        raw = np.loadtxt(
            FIXTURE / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc",
            comments="#",
        )
        retained = tuple(int(item) for item in args.points_per_band.split(","))
        if len(retained) != 3 or any(item < 2 for item in retained):
            raise ValueError("--points-per-band must contain three integers >= 2")
        data = []
        for band, n_keep in enumerate(retained):
            rows = raw[(raw[:, 5] == band) & (raw[:, 10] - 2450000 > 11660) & (raw[:, 10] - 2450000 < 11668)]
            rows = rows[np.linspace(0, len(rows) - 1, min(n_keep, len(rows))).astype(int)]
            if not len(rows):
                raise RuntimeError(f"no retained data for band {band}")
            data.append(tuple(jnp.asarray(value) for value in (rows[:, 10] - 2450000, rows[:, 1], rows[:, 2])))

        posterior = np.load(POSTERIOR)
        map_index = np.argmax(posterior["bridge_log_prob"] + posterior["reference_log_prob"])
        y_map = np.asarray(posterior["theta_samples"][map_index, :9])
        # z = (t0, log tE, u0, log rho, log q, log s, alpha[rad], piEN, piEE)
        center = jnp.asarray([y_map[0], np.log(y_map[1]), y_map[2], np.log(y_map[3]), np.log(y_map[4]), np.log(y_map[5]), y_map[6], y_map[7], y_map[8]])
        magfn = make_roman_l2_magnification(11662.0)

        def loglike(z):
            total = 0.0
            for (times, flux, sigma), limb_darkening in zip(data, LIMB_DARKENING):
                magnification = magfn(
                    z[0], z[2], jnp.exp(z[1]), jnp.exp(z[3]), jnp.exp(z[4]), jnp.exp(z[5]),
                    z[6] * 180.0 / jnp.pi, z[7], z[8], times,
                    tol=1e-3, retol=1e-4, default_strategy=STRATEGY,
                    limb_darkening_coeff=limb_darkening,
                )
                weight = sigma ** -2
                normal = jnp.array([
                    [jnp.sum(weight * magnification * magnification), jnp.sum(weight * magnification)],
                    [jnp.sum(weight * magnification), jnp.sum(weight)],
                ])
                rhs = jnp.array([jnp.sum(weight * magnification * flux), jnp.sum(weight * flux)])
                source_flux, blend_flux = jnp.linalg.solve(normal, rhs)
                residual = (flux - source_flux * magnification - blend_flux) / sigma
                total += -0.5 * jnp.sum(residual * residual + jnp.log(2 * jnp.pi * sigma * sigma))
            return total

        def model():
            z = numpyro.sample(
                "z",
                dist.Normal(center, jnp.array([0.01, 0.08, 0.008, 0.15, 0.15, 0.08, 0.08, 0.08, 0.08])).to_event(1),
            )
            numpyro.factor("profiled_lightcurve", args.likelihood_beta * loglike(z))

        # The production posterior is extremely narrow in several coordinates.
        # Start the guide locally, then let SVI expand it; an 0.1 default scale
        # makes almost every initial contour evaluation irrelevant and unstable.
        guide = AutoLowRankMultivariateNormal(
            model, rank=6, init_loc_fn=init_to_value(values={"z": center}), init_scale=args.init_scale,
        )
        svi = SVI(model, guide, ClippedAdam(args.learning_rate, clip_norm=10.0), Trace_ELBO(num_particles=args.particles))
        state = svi.init(jax.random.key(args.seed))
        losses = []
        for step in range(args.steps):
            state, loss = svi.update(state)
            loss = float(loss)
            if not np.isfinite(loss):
                raise FloatingPointError(f"non-finite ELBO at step {step}: {loss}")
            losses.append(loss)
            if step % 10 == 0 or step + 1 == args.steps:
                (out / "progress.json").write_text(json.dumps({"status": "running", "step": step + 1, "loss": loss}) + "\n")

        latent_draws = np.asarray(guide.sample_posterior(jax.random.key(args.seed + 1), svi.get_params(state), sample_shape=(args.draws,))["z"])
        qy_draws = np.c_[
            latent_draws[:, 0], np.exp(latent_draws[:, 1]), latent_draws[:, 2], np.exp(latent_draws[:, 3]),
            np.exp(latent_draws[:, 4]), np.exp(latent_draws[:, 5]), latent_draws[:, 6:],
        ]
        weights = np.asarray(posterior["weights"])
        weights /= weights.sum()
        production_draws = np.asarray(posterior["theta_samples"][:, :9])
        production_mean = weights @ production_draws
        production_sd = np.sqrt(weights @ ((production_draws - production_mean) ** 2))
        summary = {
            "status": "complete", "finite_loss": True, "loss_initial": losses[0], "loss_final": losses[-1],
            "n_epochs": [len(band[0]) for band in data], "strategy": STRATEGY,
            "learning_rate": args.learning_rate, "init_scale": args.init_scale,
            "likelihood_beta": args.likelihood_beta, "particles": args.particles,
            "points_per_band": retained,
            "svi_mean": qy_draws.mean(axis=0).tolist(), "svi_sd": qy_draws.std(axis=0).tolist(),
            "production_mean": production_mean.tolist(), "production_sd": production_sd.tolist(),
            "model": "3-band profiled flux; microlux Earth+Roman-L2 parallax; gamma=0",
        }
        np.savez_compressed(out / "svi_qy.npz", samples=qy_draws, latent_samples=latent_draws, loss=np.asarray(losses), center=np.asarray(center))
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "progress.json").write_text(json.dumps(summary) + "\n")
        print(json.dumps(summary))
    except Exception as exc:
        (out / "progress.json").write_text(json.dumps({"status": "failed", "error": repr(exc)}) + "\n")
        raise


if __name__ == "__main__":
    main()
