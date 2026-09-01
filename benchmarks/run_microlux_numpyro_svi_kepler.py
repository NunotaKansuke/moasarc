"""Full high-order microlux/NumPyro SVI for the Roman caustic fixture.

The guide is over the production optimizer coordinates
``(t0,tE,u0,rho,log q,log s,alpha,piEN,piEE,g1,g2,g3,lom_szs,lom_ar)``.
It includes finite-source limb darkening, VBM-compatible Kepler evolution,
the fixture-calibrated Roman observer parallax table, and an optional exact
copy of the production source-flux/theta-star Sobol marginalization.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from functools import partial
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
import numpy as np
import numpyro
import numpyro.distributions as dist
from microlux.lom import elliptic_orbital_motion_3d
from microlux.basic_function import to_lowmass
from microlux.trajectory_model import binary_mag_from_trajectory, point_light_curve_from_trajectory_l
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoBNAFNormal, AutoIAFNormal, AutoLowRankMultivariateNormal
from numpyro.infer.initialization import init_to_value
from numpyro.optim import ClippedAdam


ROOT = Path("/rogue1_8/nunota/moasarc")
FIXTURE = ROOT / "tests/data/roman_caustic_physical_gulls"
POSTERIOR = Path("/rogue1_8/nunota/moasarc-laps/runs/psk_gamma_production_20260723_final/posterior.npz")
LAPS = Path("/rogue1_8/nunota/moasarc-laps")
LIMB = (0.358, 0.486, 0.273)
# hmc_repro's production-tested contour ladder.  The higher validation ladder
# is reserved for the VBM agreement test; compiling it through a 14-D ELBO
# creates an unnecessarily huge XLA program.
STRATEGY = (30, 30, 60, 120, 240)


def _table():
    path = ROOT / "benchmarks/microlux_vbm_parallax_table.py"
    spec = importlib.util.spec_from_file_location("microlux_vbm_table", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.load_or_build()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/microlux_numpyro_svi_kepler")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--init-scale", type=float, default=1e-4)
    parser.add_argument("--wide-physical", action="store_true",
                        help="start with a conservative scale in parallax, orbital, and "
                             "source-population directions; intended for full gapmoe SVI")
    parser.add_argument("--particles", type=int, default=2)
    parser.add_argument("--points-per-band", default="128,64,64")
    parser.add_argument("--bestfit", type=Path,
                        help=".npy file containing one 14D production-optimizer best-fit; "
                             "uses no posterior samples")
    parser.add_argument("--gapmoe", action="store_true",
                        help="add differentiable gapmoe physical/CMD posterior term at profiled fluxes")
    parser.add_argument("--exact-source-marginal", action="store_true",
                        help="replace the profiled-flux gapmoe plug-in with the production "
                             "Student-t flux and theta-star Sobol marginal")
    parser.add_argument("--sample-theta-star", action="store_true",
                        help="keep production theta-star scatter as one auxiliary SVI latent "
                             "while profiling the narrow flux conditionals")
    parser.add_argument("--guide", choices=("lowrank", "iaf", "bnaf"), default="lowrank",
                        help="variational family; bnaf/iaf capture non-Gaussian correlations")
    parser.add_argument("--flow-layers", type=int, default=2,
                        help="number of autoregressive flow transforms")
    parser.add_argument("--flow-hidden", type=int, default=32,
                        help="hidden width multiplier (BNAF) or hidden width (IAF)")
    return parser.parse_args()


def main():
    args = parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    raw = np.loadtxt(FIXTURE / "roman_caustic_physical/roman_caustic_physical_0_0_9008.det.lc", comments="#")
    keep = tuple(int(value) for value in args.points_per_band.split(","))
    if len(keep) != 3 or min(keep) < 3:
        raise ValueError("--points-per-band must have three entries >=3 for flux marginalization")
    data = []
    for band, n in enumerate(keep):
        rows = raw[(raw[:, 5] == band) & (raw[:, 10] - 2450000.0 > 11660.0) & (raw[:, 10] - 2450000.0 < 11668.0)]
        rows = rows[np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)]
        data.append(tuple(jnp.asarray(value) for value in (rows[:, 10] - 2450000.0, rows[:, 1], rows[:, 2])))
    table_time, delta_n, delta_e = _table()
    table_time = jnp.asarray(table_time); delta_n = jnp.asarray(delta_n); delta_e = jnp.asarray(delta_e)

    if args.bestfit is not None:
        center_optimizer = np.asarray(np.load(args.bestfit), float).reshape(-1)
        if center_optimizer.shape != (14,):
            raise ValueError("--bestfit must contain exactly 14 optimizer-space values")
        bestfit_source = str(args.bestfit)
    else:
        # Fixture-only convenience.  Operational runs must provide --bestfit,
        # which keeps this pre-run independent of an existing posterior.
        posterior = np.load(POSTERIOR)
        score = posterior["bridge_log_prob"] + posterior["reference_log_prob"]
        center_optimizer = np.asarray(posterior["u_samples"][int(np.argmax(score))], float)
        bestfit_source = "production-posterior MAP (fixture benchmark convenience)"
    # Stable variational coordinates: the production sampler stores only q/s
    # logarithmically, whereas a normal guide must also log tE and rho.
    center_internal = center_optimizer.copy()
    center_internal[[1, 3]] = np.log(center_internal[[1, 3]])
    center = jnp.asarray(center_internal)
    # These are broad, but local enough that adaptive contour derivatives are
    # evaluated on the same planetary-caustic mode from the first update.
    scale = jnp.asarray([.015, .03, .004, .07, .12, .06, .04, .04, .04,
                         .0015, .004, .002, .20, .15])
    if args.wide_physical:
        # The light curve sets the first six axes tightly, but the full
        # gapmoe posterior can be wide/non-Gaussian in parallax, orbital and
        # source-population axes.  Keep a finite, data-independent envelope
        # there so the ELBO cannot begin with zero coverage of that mode.
        scale = jnp.asarray([.015, .03, .004, .07, .12, .06, .04, .06, .04,
                             .0015, .004, .0025, .80, .45])

    def to_optimizer(z):
        return z.at[1].set(jnp.exp(z[1])).at[3].set(jnp.exp(z[3]))

    # Production's flat boxes, represented in the SVI's ``z`` coordinates
    # (log tE, log rho, log q and log s).  A logistic map makes these exact
    # hard bounds intrinsic to the flow rather than an unstable -inf barrier.
    z_lower = jnp.asarray((11661.0, jnp.log(15.0), .005, jnp.log(.0008), jnp.log(1.e-4), jnp.log(.6),
                           -.5, -.5, -.5, -3., -3., -3., -250., -60.))
    z_upper = jnp.asarray((11663.0, jnp.log(45.0), .10, jnp.log(.008), jnp.log(1.e-2), jnp.log(1.4),
                           .5, .5, .5, 3., 3., 3., 250., 60.))
    fraction = jnp.clip((center - z_lower) / (z_upper - z_lower), 1.e-6, 1. - 1.e-6)
    raw_center = jnp.log(fraction) - jnp.log1p(-fraction)
    local_derivative = (z_upper - z_lower) * fraction * (1. - fraction)
    raw_scale = jnp.minimum(scale / local_derivative, .25)

    def bounded_z(raw):
        return z_lower + (z_upper - z_lower) * jax.nn.sigmoid(raw)

    def production_coordinate_jacobian(z, raw):
        # p(u) du -> p(z) dz -> p(raw) draw.  q,s are already logarithmic
        # production axes, so only tE and rho contribute to du/dz.
        logistic = jax.nn.log_sigmoid(raw) + jax.nn.log_sigmoid(-raw)
        return z[1] + z[3] + jnp.sum(jnp.log(z_upper - z_lower) + logistic)
    galaxy = source_info = None
    if args.gapmoe:
        # Production's real gapmoe Model is itself JAX differentiable.  Insert
        # the LAPS package path before loading its unchanged fixture driver.
        import moasarc
        lap_package = str(LAPS / "python/moasarc")
        if lap_package not in moasarc.__path__:
            moasarc.__path__.insert(0, lap_package)
        sys.modules.pop("moasarc.laps", None)
        driver_path = LAPS / "benchmarks/run_roman_caustic_physical_psk_gamma_production.py"
        spec = importlib.util.spec_from_file_location("microlux_svi_gapmoe_driver", driver_path)
        driver = importlib.util.module_from_spec(spec); sys.modules[spec.name] = driver; spec.loader.exec_module(driver)
        galaxy = driver.build_galaxy()
        source_info = {"theta_star_mas": float(driver._payload()["source"]["theta_star_mas"]),
                       "fraction": dict(driver.SOURCE_FRACTION), "magnitude": dict(driver.SOURCE_MAG),
                       "vEarth": driver._vEarth()}
    if args.exact_source_marginal and not args.gapmoe:
        raise ValueError("--exact-source-marginal requires --gapmoe")
    if args.exact_source_marginal:
        # Match _ThetaStarTerm._qmc: three flux-conditionals plus one
        # theta-star scatter node, all tied by a deterministic Sobol axis.
        from scipy.special import ndtri, stdtrit
        from scipy.stats import qmc
        samples = 16
        sobol = qmc.Sobol(d=4, scramble=True, seed=20260723).random_base2(4)
        epsilon = np.finfo(float).eps
        sobol = np.clip(sobol, epsilon, 1.0 - epsilon)
        flux_quantiles = jnp.asarray(np.column_stack([
            stdtrit(len(data[index][0]) - 2, sobol[:, index])
            for index in range(3)
        ]))
        theta_quantiles = jnp.asarray(ndtri(sobol[:, 3]))

    def trajectory_and_separation(u, times):
        d_n = jnp.interp(times, table_time, delta_n.real) + 1j * jnp.interp(times, table_time, delta_n.imag)
        d_e = jnp.interp(times, table_time, delta_e.real) + 1j * jnp.interp(times, table_time, delta_e.imag)
        global_source = -((times - u[0]) / u[1] + 1j * u[2]) + u[7] * d_n + u[8] * d_e
        separation, angle, _sz = elliptic_orbital_motion_3d(
            times, jnp.exp(u[5]), u[6], u[9], u[10], u[11], u[12], u[13], 11662.0,
        )
        # VBM Kepler convention: source sky -> instantaneous lens frame is
        # exp(+i angle), not microlux's generic rotating-frame helper sign.
        trajectory = global_source * jnp.exp(1j * angle)
        return trajectory, separation

    def dynamic_point_magnification(trajectory, separation, u, tol):
        """Point/quadrupole branch for a time-varying Kepler separation."""
        def one_epoch(args):
            source, sep = args
            mag, ok = point_light_curve_from_trajectory_l(
                to_lowmass(sep, jnp.exp(u[4]), jnp.atleast_1d(source)), sep,
                jnp.exp(u[4]), u[3], tol,
            )
            return mag[0], ok[0]
        return lax.map(one_epoch, (trajectory, separation))

    # Fixed point/contour branches are the same differentiability safeguard
    # used by hmc_repro.  They also prevent every off-caustic epoch from
    # expanding a limb-darkened contour program inside every ELBO update.
    masked_data = []
    center_u = to_optimizer(center)
    for (times, flux, sigma) in data:
        center_trajectory, center_separation = trajectory_and_separation(center_u, times)
        _point_mag, point_ok = dynamic_point_magnification(center_trajectory, center_separation, center_u, 3e-4)
        contour = np.flatnonzero(~np.asarray(point_ok))
        # One neighbor each side makes the assignment conservative under the
        # small variational movements used during adaptation.
        contour = np.unique(np.clip(np.r_[contour - 1, contour, contour + 1], 0, len(times) - 1)).astype(np.int32)
        approx = np.setdiff1d(np.arange(len(times), dtype=np.int32), contour)
        masked_data.append((times, flux, sigma, jnp.asarray(contour), jnp.asarray(approx)))

    def magnification(u, times, limb, contour_index, approx_index):
        result = jnp.zeros(len(times), dtype=times.dtype)
        if len(approx_index):
            trajectory, separation = trajectory_and_separation(u, times[approx_index])
            point, _ok = dynamic_point_magnification(trajectory, separation, u, 1e-4)
            result = result.at[approx_index].set(point)
        if len(contour_index):
            trajectory, separation = trajectory_and_separation(u, times[contour_index])
            contour = binary_mag_from_trajectory(trajectory, u[3], jnp.exp(u[4]), separation,
                                                  tol=1e-4, retol=1e-4, default_strategy=STRATEGY,
                                                  limb_darkening_coeff=limb)
            result = result.at[contour_index].set(contour)
        return result

    def profiled_terms(z):
        u = to_optimizer(z)
        total = 0.0
        fluxes = []
        conditionals = []
        for (times, flux, sigma, contour_index, approx_index), limb in zip(masked_data, LIMB):
            mag = magnification(u, times, limb, contour_index, approx_index)
            weight = sigma ** -2
            normal = jnp.array(((jnp.sum(weight * mag * mag), jnp.sum(weight * mag)),
                                (jnp.sum(weight * mag), jnp.sum(weight))))
            rhs = jnp.array((jnp.sum(weight * mag * flux), jnp.sum(weight * flux)))
            coeff = jnp.linalg.solve(normal, rhs)
            residual = (flux - coeff[0] * mag - coeff[1]) / sigma
            chi2 = jnp.sum(residual * residual)
            dof = len(times) - 2
            determinant = jnp.linalg.det(normal)
            # This is LightCurveLikelihood(flux="marginalize")'s exact
            # Gaussian marginal, not a profiled -chi2/2 surrogate.
            total += -0.5 * dof * jnp.log(chi2) - 0.5 * jnp.log(determinant)
            fluxes.append(coeff)
            variance = chi2 / dof * jnp.sum(weight) / determinant
            conditionals.append((coeff[0], jnp.sqrt(variance)))
        return total, fluxes, conditionals

    def loglike(z):
        return profiled_terms(z)[0]

    def gapmoe_log_prior(z, fluxes, theta_star_z=0.0):
        # This is the exact gapmoe physical/CMD density at the analytically
        # profiled source fluxes.  It is a differentiable plug-in treatment;
        # the production model's Sobol flux marginal remains the final pocoMC
        # target and is explicitly checked after proposal construction.
        source_flux = fluxes[0][0]
        log_theta = (jnp.log(source_info["theta_star_mas"])
                     + .5 * jnp.log(source_flux / source_info["fraction"]["F146"])
                     + .05 * theta_star_z)
        magnitudes = {
            f"{band}mag": source_info["magnitude"][band] - 2.5 * jnp.log10(fluxes[index][0] / source_info["fraction"][band])
            for index, band in enumerate(("F146", "F087", "F213"))
        }
        u = to_optimizer(z)
        theta = u.at[4].set(jnp.exp(u[4])).at[5].set(jnp.exp(u[5]))
        return galaxy.log_joint_density(theta, magnitudes=magnitudes,
                                        context={"vEarth": source_info["vEarth"], "thS": jnp.exp(log_theta)})

    def gapmoe_source_marginal(z, conditionals):
        """Production-equivalent flux/theta-star QMC integral in JAX."""
        source_fluxes = jnp.stack([
            mean + scale * flux_quantiles[:, index]
            for index, (mean, scale) in enumerate(conditionals)
        ], axis=1)
        positive = jnp.all(jnp.isfinite(source_fluxes) & (source_fluxes > 0.0), axis=1)
        # Match _ThetaStarTerm: keep invalid nodes numerically harmless during
        # JAX evaluation and give them exactly zero integral weight below.
        source_fluxes = jnp.where(source_fluxes > 0.0, source_fluxes, 1.0)
        log_theta = (jnp.log(source_info["theta_star_mas"])
                     + .5 * jnp.log(source_fluxes[:, 0] / source_info["fraction"]["F146"])
                     + .05 * theta_quantiles)
        magnitudes = {
            f"{band}mag": source_info["magnitude"][band]
            - 2.5 * jnp.log10(source_fluxes[:, index] / source_info["fraction"][band])
            for index, band in enumerate(("F146", "F087", "F213"))
        }
        u = to_optimizer(z)
        theta = u.at[4].set(jnp.exp(u[4])).at[5].set(jnp.exp(u[5]))
        def one_node(args):
            th_s, f146, f087, f213 = args
            mags = {"F146mag": f146, "F087mag": f087, "F213mag": f213}
            return galaxy.log_joint_density(theta, magnitudes=mags,
                                            context={"vEarth": source_info["vEarth"], "thS": th_s})
        # lax.map lowers to a loop rather than cloning the gapmoe program for
        # every Sobol node, keeping the first XLA compile bounded.
        values = lax.map(one_node, (jnp.exp(log_theta), magnitudes["F146mag"],
                                    magnitudes["F087mag"], magnitudes["F213mag"]))
        values = jnp.where(positive, values, -jnp.inf)
        peak = jnp.max(values)
        return peak + jnp.log(jnp.mean(jnp.exp(values - peak)))

    def model():
        # Standardize all axes before presenting them to the Gaussian guide;
        # a scalar guide init_scale then means the same relative spread for
        # log-rho and for the much smaller gamma-rate coordinates.
        dim = 15 if args.sample_theta_star else 14
        w = numpyro.sample("w", dist.Normal(jnp.zeros(dim), jnp.ones(dim)).to_event(1))
        raw = raw_center + raw_scale * w[:14]
        z = bounded_z(raw)
        # ``w ~ N(0,I)`` is solely an unconstrained coordinate carrier for
        # NumPyro's autoguide.  Cancel it exactly: retaining it would add an
        # unintended local Gaussian prior and collapse the real broad modes.
        numpyro.factor("cancel_auxiliary_normal", -jnp.sum(dist.Normal(0., 1.).log_prob(w[:14])))
        numpyro.factor("production_box_measure", production_coordinate_jacobian(z, raw))
        # Production's q/s are represented in log optimizer axes already.
        lightcurve, fluxes, conditionals = profiled_terms(z)
        numpyro.factor("profiled_high_order_lightcurve", lightcurve)
        if args.gapmoe:
            physical = (gapmoe_source_marginal(z, conditionals)
                        if args.exact_source_marginal else
                        gapmoe_log_prior(z, fluxes, w[14] if args.sample_theta_star else 0.0))
            numpyro.factor("gapmoe_physical_cmd", jnp.nan_to_num(
                physical, nan=-1.0e6, neginf=-1.0e6, posinf=-1.0e6
            ))

    init = init_to_value(values={"w": jnp.zeros(15 if args.sample_theta_star else 14)})
    if args.guide == "lowrank":
        guide = AutoLowRankMultivariateNormal(model, rank=10, init_loc_fn=init, init_scale=args.init_scale)
    elif args.guide == "iaf":
        dim = 15 if args.sample_theta_star else 14
        if args.flow_hidden < dim:
            raise ValueError(f"--flow-hidden must be >= {dim} for IAF")
        guide = AutoIAFNormal(model, num_flows=args.flow_layers,
                              hidden_dims=[args.flow_hidden, args.flow_hidden], init_loc_fn=init)
    else:
        guide = AutoBNAFNormal(model, num_flows=args.flow_layers,
                               hidden_factors=[args.flow_hidden, args.flow_hidden], init_loc_fn=init)
    svi = SVI(model, guide, ClippedAdam(args.learning_rate, clip_norm=10.0),
              Trace_ELBO(num_particles=args.particles))
    state = svi.init(jax.random.key(args.seed)); losses = []
    for step in range(args.steps):
        state, loss = svi.update(state); loss = float(loss)
        if not np.isfinite(loss):
            raise FloatingPointError(f"non-finite ELBO at step {step}")
        losses.append(loss)
        if step % 20 == 0:
            (args.output / "progress.json").write_text(json.dumps({"status":"running", "step":step + 1, "loss":loss}) + "\n")
    standardized = np.asarray(guide.sample_posterior(jax.random.key(args.seed + 1), svi.get_params(state), sample_shape=(args.draws,))["w"])
    raw_draws = np.asarray(raw_center) + standardized[:, :14] * np.asarray(raw_scale)
    latent = np.asarray(bounded_z(jnp.asarray(raw_draws)))
    samples = np.asarray(jax.vmap(to_optimizer)(jnp.asarray(latent)))
    np.savez_compressed(args.output / "svi_full_optimizer.npz", samples=samples, latent_samples=latent,
                        theta_star_z=standardized[:, 14] if args.sample_theta_star else np.empty(0),
                        loss=np.asarray(losses), center=np.asarray(center), scale=np.asarray(scale),
                        raw_center=np.asarray(raw_center), raw_scale=np.asarray(raw_scale),
                        z_lower=np.asarray(z_lower), z_upper=np.asarray(z_upper))
    summary = {"status":"complete", "loss_initial":losses[0], "loss_final":losses[-1], "steps":args.steps,
               "n_epochs":[len(item[0]) for item in data], "n_contour":[len(item[3]) for item in masked_data], "strategy":STRATEGY, "guide":args.guide, "flow_layers":args.flow_layers, "flow_hidden":args.flow_hidden, "gapmoe":args.gapmoe, "exact_source_marginal":args.exact_source_marginal, "sample_theta_star":args.sample_theta_star, "bestfit_source":bestfit_source,
               "mean":samples.mean(0).tolist(), "sd":samples.std(0).tolist()}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
