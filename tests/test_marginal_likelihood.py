import jax

jax.config.update("jax_enable_x64", True)

import math

import numpy as np
import pytest

import moasarc
from moasarc.lightcurve import MarginalLightCurveLikelihood


PARAMETERS = {
    "t0": 0.0, "tE": 1.0, "u0": 0.2, "alpha": 0.3,
    "s": 1.2, "q": 0.1, "rho": 0.01,
}


def _data(name, seed, count=6):
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(-0.6, 0.6, count))
    errors = rng.uniform(0.02, 0.06, count)
    flux = 1.5 + 0.4 * rng.normal(size=count) * errors * 10
    return moasarc.LightCurveData(time, flux, errors, name=name)


def _model(sampled=()):
    event = moasarc.Event("synthetic").add(_data("I", 1)).add(_data("V", 2))
    model = moasarc.BayesModel(
        event=event, engine="vbm", microlensing=moasarc.MicrolensModel()
    )
    model.photometry(reference="I", noise="marginal", sampled_flux=sampled)
    for name in sampled:
        model.prior(f"Fs_{name}", moasarc.LogNormal(1.0, 1.0))
    return model


def _single_node(component, r):
    component._r2 = np.asarray([r**2])
    component._log_weight = np.asarray([0.0])


def _brute_force(term, values, r, fs=None):
    """Numerical integral over Fs, Fb and the error scale K at fixed floor ratio r."""

    data = term.data
    a = np.asarray(term.curve.magnification(data.time, values), dtype=float)
    y = np.asarray(data.flux, dtype=float)
    q2 = np.asarray(data.normalized_flux_err, dtype=float) ** 2
    sigma0 = np.sqrt(q2 + r**2)
    # Generous grids centred on the weighted least-squares solution.
    design = np.column_stack((a, np.ones_like(a))) / sigma0[:, None]
    beta, *_ = np.linalg.lstsq(design, y / sigma0, rcond=None)
    cov = np.linalg.inv(design.T @ design)
    if fs is not None:
        design = design[:, 1:]
        beta, *_ = np.linalg.lstsq(design, (y - fs * a) / sigma0, rcond=None)
        beta = np.concatenate(([fs], beta))
        cov = np.linalg.inv(design.T @ design)
        cov = np.diag(np.concatenate(([0.0], np.diag(cov))))
    # Grids scale with the fitted error scale khat so the posterior is resolved.
    resid0 = y - beta[0] * a - beta[1]
    khat = math.sqrt(np.sum((resid0 / sigma0) ** 2) / max(y.size - (2 if fs is None else 1), 1))
    scale = np.sqrt(np.diag(cov)) * khat
    fs_grid = np.linspace(beta[0] - 30 * scale[0], beta[0] + 30 * scale[0], 401) if fs is None else np.asarray([fs])
    fb_grid = np.linspace(beta[1] - 30 * scale[1], beta[1] + 30 * scale[1], 401)
    k_grid = khat * np.exp(np.linspace(np.log(3e-2), np.log(30.0), 1500))
    chi2 = np.empty((fs_grid.size, fb_grid.size))
    for i, source in enumerate(fs_grid):
        resid = (y[None, :] - source * a[None, :] - fb_grid[:, None]) / sigma0[None, :]
        chi2[i] = np.sum(resid**2, axis=1)
    n = y.size
    # int dK/K K^-n exp(-chi2 / (2K^2)) per (Fs, Fb) point, in log space.
    log_k = np.log(k_grid)
    integrand = (-n * log_k)[None, None, :] - 0.5 * chi2[:, :, None] / k_grid**2
    peak = integrand.max(axis=2)
    inner = peak + np.log(np.trapz(np.exp(integrand - peak[:, :, None]), log_k, axis=2))
    norm = -0.5 * n * math.log(2 * math.pi) - np.sum(np.log(sigma0))
    field = norm + inner
    top = field.max()
    weights = np.exp(field - top)
    if fs is None:
        total = np.trapz(np.trapz(weights, fb_grid, axis=1), fs_grid)
    else:
        total = np.trapz(weights[0], fb_grid)
    return top + math.log(total)


@pytest.mark.vbm
@pytest.mark.parametrize("sampled", [(), ("I",)])
def test_marginal_matches_brute_force_integral_at_fixed_floor(sampled):
    model = _model(sampled)
    values = dict(PARAMETERS, Fs_I=1.3, Fs_V=1.1)
    component = model.likelihood("marginal")
    _single_node(component, 0.04)
    for term in component._terms:
        name = term.data.name
        expected = _brute_force(
            term, values, 0.04, fs=values["Fs_I"] if name in sampled else None
        )
        actual = float(component._dataset_log_density(term, values))
        assert actual == pytest.approx(expected, abs=2.0e-3)


@pytest.mark.vbm
def test_floor_quadrature_converges():
    values = dict(PARAMETERS)
    coarse = _model().likelihood("marginal", jitter_nodes=24)
    fine = _model().likelihood("marginal", jitter_nodes=96)
    assert float(coarse.log_density(values)) == pytest.approx(
        float(fine.log_density(values)), abs=1.0e-4
    )


@pytest.mark.vbm
def test_marginal_model_exposes_only_geometry_and_sampled_fluxes():
    model = _model(("I",))
    component = model.likelihood("marginal")
    assert component.required_flux_parameters == ("Fs_I",)
    assert "Fb_I" not in component.required_parameters
    assert "Fs_V" not in component.required_parameters
    with pytest.raises(ValueError, match="integrates these fluxes out"):
        bad = _model(("I",))
        bad.prior("Fb_I", moasarc.Normal(0.0, 1.0))
        bad.likelihood("marginal")
    with pytest.raises(ValueError, match="requires likelihood\\('marginal'\\)"):
        model2 = _model(())
        model2.likelihood("gaussian")


@pytest.mark.vbm
def test_marginal_gradient_is_finite():
    component = _model(("I",)).likelihood("marginal")
    names = ("t0", "u0", "tE")

    def value(x):
        values = dict(PARAMETERS, Fs_I=1.3)
        for name, item in zip(names, x):
            values[name] = item
        return component.log_density(values)

    grad = jax.grad(value)(np.asarray([PARAMETERS[name] for name in names]))
    assert np.all(np.isfinite(np.asarray(grad)))


def _relation(source_flux):
    import jax.numpy as jnp

    return (
        0.3 * jnp.log(source_flux["I"] / source_flux["V"]) - 6.0,
        0.05 + 0.0 * source_flux["I"],
    )


def _physical_model(sampled):
    """Synthetic event whose fluxes follow the model, so Fs is well determined."""

    count = 40
    datasets = []
    for name, seed, fs, fb in (("I", 1, 1.2, 0.3), ("V", 2, 0.8, 0.1)):
        rng = np.random.default_rng(seed)
        time = np.sort(rng.uniform(-0.6, 0.6, count))
        datasets.append((name, time, fs, fb, rng))
    probe = moasarc.Event("synthetic")
    for name, time, fs, fb, rng in datasets:
        probe.add(moasarc.LightCurveData(time, np.ones(count), np.full(count, 0.03), name=name))
    pm = moasarc.BayesModel(event=probe, engine="vbm", microlensing=moasarc.MicrolensModel())
    pm.photometry(reference="I", noise="marginal", sampled_flux=())
    pc = pm.likelihood("marginal")
    truth = {
        term.data.name: np.asarray(term.curve.magnification(term.data.time, PARAMETERS))
        for term in pc._terms
    }
    event = moasarc.Event("synthetic")
    for name, time, fs, fb, rng in datasets:
        err = np.full(count, 0.03)
        flux = fs * truth[name] + fb + err * rng.normal(size=count)
        event.add(moasarc.LightCurveData(time, flux, err, name=name))
    model = moasarc.BayesModel(event=event, engine="vbm", microlensing=moasarc.MicrolensModel())
    model.photometry(reference="I", noise="marginal", sampled_flux=sampled)
    return model


def _theta_term_of(model):
    from moasarc.theta import _ThetaStarTerm

    return next(t.component for t in model._terms
                if isinstance(getattr(t, "component", None), _ThetaStarTerm))


@pytest.mark.vbm
@pytest.mark.parametrize("nodes", [16, 32])
def test_flux_integration_matches_dense_quadrature_of_sampled_version(nodes):
    values = dict(PARAMETERS, theta_star=math.exp(0.3 * math.log(1.2 / 0.8) - 6.0))
    model = _physical_model(("I", "V"))
    model.theta_star(relation=_relation)
    component = model.likelihood("marginal", flux_nodes=nodes)
    integrated = float(component.log_density(values))

    ref_model = _physical_model(("I", "V"))
    ref_model.theta_star(relation=_relation)
    ref_model.prior("Fs_I", moasarc.LogNormal(1.0, 3.0))
    ref_model.prior("Fs_V", moasarc.LogNormal(1.0, 3.0))
    ref = ref_model.likelihood("marginal")
    relation = _theta_term_of(ref_model)
    ci, si = (float(v) for v in component._flux_grid(component._terms[0], values))
    cv, sv = (float(v) for v in component._flux_grid(component._terms[1], values))
    fi = np.linspace(ci - 10 * si, ci + 10 * si, 161)
    fv = np.linspace(cv - 10 * sv, cv + 10 * sv, 161)

    def sampled_log_density(fs_i, fs_v):
        point = dict(values, Fs_I=fs_i, Fs_V=fs_v)
        return ref.log_density(point) + relation.log_density(point)

    # Batch one row at a time to bound memory on the full reference grid.
    row = jax.jit(jax.vmap(sampled_log_density, in_axes=(None, 0)))
    grid = np.stack([np.asarray(row(fs_i, fv)) for fs_i in fi])
    top = grid.max()
    total = np.trapz(np.trapz(np.exp(grid - top), fv, axis=1), fi)
    assert integrated == pytest.approx(top + math.log(total), abs=5.0e-3)


@pytest.mark.vbm
def test_flux_integration_gradient_is_finite():
    model = _physical_model(("I", "V"))
    model.theta_star(relation=_relation)
    component = model.likelihood("marginal", flux_nodes=16)
    names = ("t0", "u0", "tE", "theta_star")

    def value(x):
        values = dict(PARAMETERS)
        for name, item in zip(names, x):
            values[name] = item
        return component.log_density(values)

    x0 = np.asarray([PARAMETERS["t0"], PARAMETERS["u0"], PARAMETERS["tE"], 0.0025])
    assert np.all(np.isfinite(np.asarray(jax.grad(value)(x0))))
