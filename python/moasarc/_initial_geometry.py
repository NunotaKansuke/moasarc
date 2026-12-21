"""Local initialization for a single photometric solution, in sampler coordinates."""

from time import perf_counter

import numpy as np

from .lightcurve import LightCurveLikelihood
from .priors import Cauchy, HalfCauchy, Prior


def _noise_profile(data, magnification, physical, priors, blocks):
    """Profile the band fluxes at each floor, then integrate over scale and floor.

    This is a proposal for initialization. Other target terms and cross-band
    priors are accounted for when the candidate is checked on the full target.
    """
    fs, fb = f"Fs_{data.name}", f"Fb_{data.name}"
    scale, ratio = f"error_scale_{data.name}", f"error_floor_ratio_{data.name}"
    floor_prior = priors[ratio]
    # Integrating in the half-Cauchy probability coordinate resolves low
    # floors without an event-specific upper bound. For a signed symmetric
    # prior measure the width of the lobe containing the supplied start.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    angles = (nodes + 1) * np.pi / 4
    ratios = floor_prior.scale * np.tan(angles)
    if physical[ratio] < 0:
        ratios *= -1
    offsets, scale_weights = np.polynomial.legendre.leggauss(21)
    offsets *= 7 / np.sqrt(2 * len(data))
    log_weights, positions, fits = [], [], []
    errors2 = np.square(data.normalized_flux_err)
    design = np.column_stack((magnification, np.ones(len(data))))
    free = np.array([fs in priors, fb in priors])
    supplied = np.array([physical[fs], physical[fb]])
    observed = data.flux - design[:, ~free] @ supplied[~free]
    for floor_ratio, floor_weight in zip(ratios, weights):
        variance = errors2 + floor_ratio**2
        root = np.sqrt(variance)
        flux = supplied.copy()
        if free.any():
            fit, _, rank, _ = np.linalg.lstsq(
                design[:, free] / root[:, None], observed / root, rcond=None
            )
            if rank != free.sum():
                continue
            flux[free] = fit
        flux_prior = sum(priors[k].log_prob(v) for k, v in zip((fs, fb), flux) if k in priors)
        rss = np.sum(np.square((data.flux - design @ flux) / root))
        if not np.isfinite(flux_prior) or not np.isfinite(rss) or rss <= 0:
            continue
        log_centre = 0.5 * np.log(rss / len(data))
        norm = 0.5 * np.log(variance).sum()
        for offset, scale_weight in zip(offsets, scale_weights):
            log_a = log_centre + offset
            a = np.exp(log_a)
            lp = priors[scale].log_prob(a)
            if not np.isfinite(lp):
                continue
            # dr times the Cauchy density is constant in angle; dA=A dlogA.
            log_weights.append(
                -0.5 * len(data) * np.exp(-2 * offset) - len(data) * log_a - norm
                + flux_prior + lp + log_a + np.log(floor_weight * scale_weight)
            )
            fit = {scale: a, ratio: floor_ratio, fs: flux[0], fb: flux[1]}
            positions.append([float(b.encode(fit)[0]) for b in blocks])
            fits.append(fit)
    if not positions:
        return None
    w = np.exp(np.asarray(log_weights) - max(log_weights))
    w /= w.sum()
    z = np.asarray(positions)
    # An unresolved peak has no reliable quadrature width. Fall back to the
    # joint fit/curvature in that case rather than extrapolating from one node.
    _, group = np.unique(z[:, 1], return_inverse=True)
    floor_mass = np.bincount(group, weights=w)
    if 1 / np.dot(floor_mass, floor_mass) < 3:
        return None
    # Heavy-tailed scale priors need not have a second moment. Use the
    # central 68% widths and a tail-resistant correlation for local geometry.
    quantiles = []
    for column in z.T:
        order = np.argsort(column)
        cumulative = np.cumsum(w[order]) - 0.5 * w[order]
        quantiles.append(np.interp([0.16, 0.5, 0.84], cumulative, column[order]))
    low, median, high = np.asarray(quantiles).T
    clipped = np.clip(z, low, high)
    clipped -= w @ clipped
    scatter = clipped.T @ (w[:, None] * clipped)
    sd = np.sqrt(np.diag(scatter))
    if np.any(sd == 0) or not np.all(high > low):
        return None
    widths = 0.5 * (high - low)
    covariance = scatter * np.outer(widths / sd, widths / sd)
    centered = z - median
    # Pick an actual profile solution near the centre of the occupied region.
    distance = np.sum(centered**2 / np.maximum(np.diag(covariance), 1e-20), axis=1)
    return fits[np.argmin(distance)], covariance


def _profile_bands(target, start):
    lc = target.model._pending_light_curve
    if not isinstance(lc, LightCurveLikelihood) or lc.likelihood != "gaussian":
        return start, {}
    if not lc.noise.explicit or lc.noise.config.parameterization != "absolute_ratio":
        return start, {}
    physical = dict(target.decode(start))
    priors = {p.name: p.prior for p in target._parameters}
    scalar = {
        block.names[0]: block for block in target.parameterization.blocks
        if len(block.names) == block.dimension == 1
    }
    fitted = dict(physical)
    profiles = {}
    for term in lc._terms:
        band = term.data.name
        names = (f"error_scale_{band}", f"error_floor_ratio_{band}")
        if not all(n in scalar and n in priors for n in names):
            continue
        prior = priors[names[1]]
        if not (isinstance(prior, HalfCauchy) or (isinstance(prior, Cauchy) and prior.loc == 0)):
            continue
        # Custom JAX-only priors can still use the full posterior fit.
        band_priors = [priors[n] for n in (names[0], f"Fs_{band}", f"Fb_{band}") if n in priors]
        if any(getattr(type(p), "log_prob", Prior.log_prob) is Prior.log_prob for p in band_priors):
            continue
        blocks = [scalar[n] for n in names]
        mag = np.asarray(term.curve.magnification(term.data.time, physical))
        profile = _noise_profile(term.data, mag, physical, priors, blocks)
        if profile is not None:
            values, covariance = profile
            fitted.update(values)
            indices = [target.coordinate_names.index(b.coordinate_names[0]) for b in blocks]
            profiles[band] = (indices, covariance)
    if not profiles:
        return start, {}
    updates = {k: v for k, v in fitted.items() if k in target.physical_names}
    try:
        candidate = target.encode(updates)
    except ValueError:
        # A profile fit can violate a coupled chart, e.g. positive source flux.
        return start, {}
    return candidate, profiles


def widen_from_pilot(target, covariance, samples):
    """Transport the current parallax pilot to the production chart.

    Whiten with the local covariance. Along each empirical eigenvector use
    only the excess variance observed in both halves of the pilot. In
    particular a short pilot cannot erase a locally supported direction.
    """
    missing = set(target.physical_names) - samples.keys()
    if missing:
        return covariance, {"transport_failure": f"missing physical parameters: {sorted(missing)}"}
    physical = {name: np.ravel(samples[name]) for name in target.physical_names}
    count = len(next(iter(physical.values())))
    if count < 4:
        return covariance, {"pilot_draws": count, "widened_directions": 0}
    try:
        positions = np.stack([
            target.encode({name: values[i] for name, values in physical.items()})
            for i in range(count)
        ])
    except ValueError as error:
        return covariance, {"pilot_draws": count, "transport_failure": str(error)}
    if not np.isfinite(positions).all():
        return covariance, {"pilot_draws": count, "transport_failure": "nonfinite coordinates"}
    from scipy.linalg import solve_triangular

    lower = np.linalg.cholesky(covariance)
    centred = positions - positions.mean(axis=0)
    whitened = solve_triangular(lower, centred.T, lower=True).T
    _, directions = np.linalg.eigh(whitened.T @ whitened / (count - 1))
    first, second = np.array_split(whitened @ directions, 2)
    observed = np.minimum(first.var(axis=0, ddof=1), second.var(axis=0, ddof=1))
    excess = np.maximum(observed - 1, 0)
    axes = lower @ directions
    return covariance + (axes * excess) @ axes.T, {
        "pilot_draws": count, "widened_directions": int(np.count_nonzero(excess)),
        "variance_factors": (1 + excess).tolist(),
    }


def _gaussian_photometric_information(target, position, likelihoods):
    """Expected information of independent Gaussian fluxes in sampler coordinates."""
    import jax
    import jax.numpy as jnp

    def moments(z):
        values = target.decode(z)
        fluxes, errors = [], []
        for likelihood in likelihoods:
            for term in likelihood._terms:
                prediction, _, error = likelihood._prediction(term, values)
                fluxes.append(prediction.flux)
                errors.append(error)
        return jnp.concatenate(fluxes), jnp.concatenate(errors)

    @jax.jit
    def score_direction(z, direction):
        (_, sigma), (flux_tangent, sigma_tangent) = jax.jvp(moments, (z,), (direction,))
        # Normal mean and log-scale scores are orthogonal. The variance of
        # the log-scale score is two per observation.
        return jnp.concatenate((flux_tangent / sigma, jnp.sqrt(2.) * sigma_tangent / sigma))

    jacobian = np.column_stack([
        np.asarray(score_direction(position, direction)) for direction in np.eye(target.dimension)
    ])
    information = jacobian.T @ jacobian
    if not np.isfinite(information).all():
        raise ValueError("Gaussian photometric Fisher information is non-finite")
    return information


def _estimate_initial_covariance(target, centre):
    import jax

    from .hmc import (
        FisherMetricConfig,
        _regularized_local_covariance,
        _scaled_finite_difference_hessian,
        estimate_fisher_covariance,
    )

    config = FisherMetricConfig(
        negative_curvature="absolute", derivative_method="finite_difference"
    )
    # Select whole terms so the chart and other contributions remain in the
    # compiled scalar potential. A shared label cannot identify a single term.
    labels = target.term_labels
    photometric = {
        term.label: term.component
        for term in target._component_terms
        if type(getattr(term, "component", None)) is LightCurveLikelihood
        and term.component.likelihood == "gaussian"
        and labels.count(term.label) == 1
    }
    fallback = None
    if photometric:
        try:
            information = _gaussian_photometric_information(target, centre, photometric.values())
            potential = target.build_group_potential(lambda label: label not in photometric)
            value_and_grad = jax.jit(jax.value_and_grad(lambda z: -potential(z)))
            hessian, steps = _scaled_finite_difference_hessian(
                target, centre, config, value_and_grad=value_and_grad,
                expected_information=information,
            )
            return _regularized_local_covariance(
                target, centre, hessian, config, method="photometric_fisher_with_remaining_curvature",
                derivative_step=config.finite_difference_step, used_steps=steps,
            ), None
        except (ValueError, np.linalg.LinAlgError) as error:
            fallback = str(error)
        except (TypeError, NotImplementedError) as error:
            message = str(error).lower()
            if not any(text in message for text in (
                "forward-mode autodiff", "does not support jvp", "do not support jvp",
                "jvp rule for",
            )):
                raise
            fallback = str(error)

    return estimate_fisher_covariance(target, position=centre, config=config), fallback


def prepare_geometry(target, start):
    from .inference import OptimizeConfig, _run_optimizer

    started = perf_counter()
    start = np.asarray(start)
    baseline = target.check_gradients(start)
    if not baseline.finite:
        raise ValueError("physical initial position has nonfinite posterior density or gradient")
    candidate, profiles = _profile_bands(target, start)
    check = target.check_gradients(candidate) if profiles else baseline
    accepted = bool(profiles and check.finite and check.log_density >= baseline.log_density)
    centre = candidate if accepted else start
    before = check.log_density if accepted else baseline.log_density
    mode = _run_optimizer(target, centre, OptimizeConfig(maxiter=40, maxls=12))
    if np.isfinite(mode.log_density) and mode.log_density >= before and np.isfinite(mode.gradient).all():
        centre = mode.sampler_position
    lc = target.model._pending_light_curve
    engines = {}
    for term in getattr(lc, "_terms", ()):
        curve = getattr(term, "curve", None)
        if curve is None:
            continue
        config = curve.configuration() if hasattr(curve, "configuration") else {}
        plan = config.get("plan", {})
        engines[term.data.name] = {
            "engine": getattr(curve, "name", None),
            "integrator": plan.get("integrator_id"),
            "engine_commit": plan.get("engine_commit"),
            "binary_sha256": plan.get("native_sha256"),
        }
    report = {
        "engines": engines,
        "bands": {},
        "profile_start_accepted": accepted,
        "initial_log_density": baseline.log_density,
        "prepared_log_density": float(target.log_density(centre)),
        "optimizer_evaluations": mode.function_evaluations,
        "optimizer_message": mode.message,
    }
    try:
        estimate, fallback = _estimate_initial_covariance(target, centre)
    except (ValueError, np.linalg.LinAlgError) as error:
        # A finite start can sit beside an invalid finite-difference stencil.
        # Keep the checked mode and let ordinary warmup estimate the metric.
        report.update(metric_method="default_kernel_metric", metric_failure=str(error),
                      seconds=perf_counter() - started)
        return centre, None, report
    if fallback is not None:
        report["photometric_fisher_fallback"] = fallback
    covariance = estimate.covariance.copy()
    bands = {}
    for band, (indices, profiled) in profiles.items():
        block = np.ix_(indices, indices)
        # Fluxes were profiled. Comparing to the marginal noise block avoids
        # counting the flux/noise correlations in the joint Hessian twice.
        marginal = estimate.covariance[block]
        lower = np.linalg.cholesky(marginal)
        left = np.linalg.solve(lower, profiled)
        scaled = np.linalg.solve(lower, left.T)
        eig, vec = np.linalg.eigh(0.5 * (scaled + scaled.T))
        widen = lower @ vec
        covariance[block] += (widen * np.maximum(eig - 1, 0)) @ widen.T
        bands[band] = dict(indices=indices, profile_covariance=profiled,
                           local_marginal_covariance=marginal)
    report.update(bands=bands, metric_method=estimate.method,
                  clipped_eigenvalues=estimate.clipped_eigenvalue_count,
                  seconds=perf_counter() - started)
    return centre, covariance, report
