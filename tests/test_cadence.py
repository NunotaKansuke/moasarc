from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from moasarc.cadence import _Band, PhotometricCadence
from moasarc.lightcurve import LightCurveLikelihood
from moasarc.obs import LightCurveData
from moasarc.photometry import _PhotometricNoise


@pytest.mark.parametrize("profile", [False, True])
def test_compressed_polynomial_matches_full_gradient(profile):
    # Shuffled epochs, repeated times, unequal errors and two observing windows.
    rng = np.random.default_rng(42)
    times = rng.permutation(np.r_[np.linspace(0, 0.5, 134), 0.25, 0.25, 2.0])
    data = LightCurveData(
        times,
        4 + times + rng.normal(size=len(times)),
        rng.uniform(0.05, 0.2, len(times)),
    )
    curve = SimpleNamespace(magnification=lambda t, p: 1 + p["u"] * t**2)
    term = SimpleNamespace(data=data, curve=curve)
    lc = LightCurveLikelihood(
        [data],
        curves=[term],
        likelihood="profile" if profile else "gaussian",
        _noise=_PhotometricNoise(explicit=not profile),
    )
    p = dict(u=0.4, Fs_data=2.0, Fb_data=0.7, log_k_data=0.03)
    band = _Band(term, lc, [p], 3e-6)
    assert len(band.nodes) < len(times) // 2

    def compressed(p):
        return band.log_density(curve, data.time[band.nodes], p)

    v, g = jax.value_and_grad(compressed)(p)
    ref, rg = jax.value_and_grad(lc.log_density)(p)
    np.testing.assert_allclose(v, ref, rtol=1e-12)
    for name in p:
        np.testing.assert_allclose(g[name], rg[name], rtol=1e-11, atol=1e-9)


def test_outer_rejection_retains_matching_cached_values():
    target = PhotometricCadence.__new__(PhotometricCadence)
    target.log_density = lambda z: -0.5 * jnp.sum(z * z)
    calls = []

    def full(z):
        calls.append(float(z[0]))
        return -20 * jnp.sum(z * z)

    target.full = SimpleNamespace(initial_position=np.zeros(1), log_density=full)
    result = target.sample(
        warmup=0,
        draws=100,
        seed=7,
        max_tree_depth=3,
        step_size=0.6,
        adapt_step_size=False,
        adapt_mass_matrix=False,
    )
    assert len(calls) == 1 + sum(result["full_evaluated"])
    assert np.any(result["full_evaluated"] & ~result["moved"])
    assert result["moved"].any()
    for name, coefficient in [("exact_logp", -20), ("approx_logp", -0.5)]:
        np.testing.assert_allclose(
            result[name], coefficient * result["position"][:, 0] ** 2
        )


@pytest.mark.vbm
def test_public_cadence_two_bands_with_joint_fluxes_and_warmup():
    import moasarc as m

    t = np.linspace(-0.3, 0.3, 65)
    event = m.Event()
    for name, offset in [("I", 0), ("V", 0.031)]:
        event.add(
            LightCurveData(t + offset, 2 + 0.1 * t, 0.02 * np.ones_like(t), name=name)
        )
    model = m.BayesModel(
        event=event, engine="lcbinint", microlensing=m.MicrolensModel()
    )
    model.prior("t0", m.Normal(0.0, 0.01))
    for name, value in dict(tE=1.0, u0=0.6, q=0.1, s=1.2, alpha=0.3, rho=0.005).items():
        model.fixed(name, value)
    model.photometry(reference="I")
    for name in ["I", "V"]:
        model.prior(f"Fs_{name}", m.LogNormal(1.0, 0.3))
        model.prior(f"Fb_{name}", m.Normal(0., .3))
        model.fixed(f"log_k_{name}", 0.0)
    model.likelihood("gaussian")
    cadence = model.prepare_cadence([{"t0": 0.002}])
    compressed = model.prepare_cadence(target=cadence.full,
                                       farfield=m.FarFieldProposal(u_cut=0.4, width=0.1))
    assert compressed.full is cadence.full
    probe = cadence.full.initial_position
    assert np.isfinite(compressed.value_and_grad(probe)[1]).all()
    assert abs(float(compressed.log_density(probe) - cadence.full.log_density(probe))) > 1e-8
    assert len(cadence.bands) == 2
    z = cadence.full.initial_position
    np.testing.assert_allclose(
        cadence.log_density(z), cadence.full.log_density(z), rtol=1e-7
    )
    result = cadence.sample(warmup=8, draws=6, seed=1, max_tree_depth=2)
    assert np.unique(result["step_size"]).size == 1
    assert np.isfinite(result["exact_logp"]).all()
    mixed = model.prepare_cadence(
        [{"t0": 0.002}], proposal_engine="vbm",
        proposal_numerics=m.Numerics(tol=1e-4, reltol=1e-4),
    )
    assert set(mixed.proposal_engines.values()) == {"vbm"}
    for baseline, alternative in zip(cadence.bands, mixed.bands):
        np.testing.assert_array_equal(baseline.nodes, alternative.nodes)
    assert np.isfinite(mixed.value_and_grad(z)[1]).all()
    draws = mixed.sample(warmup=8, draws=6, seed=1, max_tree_depth=2)
    np.testing.assert_allclose(draws["exact_logp"],
                               [cadence.full.log_density(q) for q in draws["position"]])


@pytest.mark.parametrize("profile", [False, True])
def test_fitted_floor_is_live_in_pointwise_proposal(profile):
    from moasarc.photometry import PhotometricNoiseConfig

    rng = np.random.default_rng(3)
    # Sparse epochs across long gaps: one block only when max_gap is infinite.
    times = np.sort(np.r_[rng.uniform(0, 40, 60), 0.5 + np.linspace(0, 0.3, 30)])
    data = LightCurveData(times, 4 + 0.01 * times**2 + rng.normal(size=times.size),
                          rng.uniform(0.05, 0.2, times.size))
    curve = SimpleNamespace(magnification=lambda t, p: 1 + p["u"] * t**2)
    term = SimpleNamespace(data=data, curve=curve)
    noise = _PhotometricNoise(
        config=PhotometricNoiseConfig("absolute_ratio"), explicit=True
    )
    lc = LightCurveLikelihood([data], curves=[term],
                              likelihood="profile" if profile else "gaussian",
                              _noise=noise)
    p = dict(u=0.01, Fs_data=2.0, Fb_data=0.7, error_scale_data=0.12,
             error_floor_ratio_data=0.3)
    split = _Band(term, lc, [p], 3e-6)
    band = _Band(term, lc, [p], 3e-6, max_gap=np.inf)
    assert band.pointwise
    assert len(band.nodes) < len(split.nodes) // 2

    def compressed(q):
        return band.log_density(curve, data.time[band.nodes], q)

    # The floor moves far from the pilot; the proposal still tracks it exactly.
    for floor in (0.3, 0.02, 2.0):
        q = {**p, "error_floor_ratio_data": floor, "u": 0.013}
        v, g = jax.value_and_grad(compressed)(q)
        ref, rg = jax.value_and_grad(lc.log_density)(q)
        np.testing.assert_allclose(v, ref, rtol=1e-11)
        for name in q:
            np.testing.assert_allclose(g[name], rg[name], rtol=1e-9, atol=1e-7)


def test_sample_writes_progress_and_checkpoint(tmp_path):
    target = PhotometricCadence.__new__(PhotometricCadence)
    target.log_density = lambda z: -0.5 * jnp.sum(z * z)
    target.full = SimpleNamespace(
        initial_position=np.zeros(2), log_density=lambda z: -0.5 * jnp.sum(z * z)
    )
    log, ckpt = tmp_path / "progress.log", tmp_path / "chain.npz"
    result = target.sample(warmup=3, draws=7, seed=2, max_tree_depth=2,
                           progress=log, checkpoint=ckpt, checkpoint_every=4)
    lines = log.read_text().splitlines()
    assert len(lines) == 10 and lines[0].startswith("warmup 1/10")
    saved = np.load(ckpt)
    np.testing.assert_array_equal(saved["position"], result["position"])
    assert saved["inverse_mass_matrix"].shape == (2,)


def test_farfield_transitions_and_central_gradient():
    import moasarc as m

    term = SimpleNamespace(data=SimpleNamespace(time=np.arange(3)))
    geometry = SimpleNamespace(pack=lambda p: (p["x"],),
                               evaluate=lambda time, x: (x, 0., 0.01, 0.1, 1.))
    term.curve = SimpleNamespace(geometry=geometry, magnification=lambda t, p: 2. + 0 * p["x"])
    x = jnp.array([0., 4., 8.])
    for kind in ("sigmoid", "smoothstep"):
        proposal = m.FarFieldProposal(4., 0.2, transition=kind)
        f = lambda x: proposal.magnification(term, {"x": x})
        values = np.asarray(f(x))
        assert values[0] == 2.
        assert np.isfinite(jax.jacfwd(f)(x)).all()
        pspl = (4.**2 + 2.) / (4. * np.sqrt(4.**2 + 4.))
        assert values[1] == pytest.approx((2. + pspl) / 2 if kind == "sigmoid" else 2.)


@pytest.mark.vbm
def test_shared_nodes_use_full_engine_pilots_and_correct_to_same_target():
    import moasarc as m

    event = m.Event()
    times = np.linspace(-0.3, 0.3, 64)
    for name, offset in [("A", 0.), ("B", 0.002)]:
        event.add(LightCurveData(times + offset, 2. + times, np.full(times.size, 0.1),
                                 name=name, band="I"))
    model = m.BayesModel(event=event, engine="lcbinint", microlensing=m.MicrolensModel())
    model.prior("t0", m.Normal(0., 0.005))
    for name, value in dict(tE=1., u0=0.6, q=0.1, s=1.2, alpha=0.3, rho=0.005).items():
        model.fixed(name, value)
    model.photometry(reference="A", noise="absolute_ratio")
    for name in ("A", "B"):
        model.prior(f"Fs_{name}", m.LogNormal(1., 0.1))
        model.prior(f"Fb_{name}", m.Normal(0.5, 0.1))
        model.fixed(f"error_scale_{name}", 0.1)
        model.fixed(f"error_floor_ratio_{name}", 0.2)
    model.likelihood("gaussian")
    target = model.compile()
    cadence = model.prepare_cadence(target=target, share_nodes=True, proposal_engine="vbm",
                                   farfield=m.FarFieldProposal(u_cut=0.55, width=0.2))
    assert [g["names"] for g in cadence.groups] == [["A", "B"]]
    assert len(cadence.groups[0]["nodes"]) < 2 * times.size
    result = cadence.sample(warmup=3, draws=4, seed=17, max_tree_depth=2)
    np.testing.assert_allclose(result["exact_logp"], [target.log_density(p) for p in result["position"]])


@pytest.mark.parametrize("method", ["sequential", "vectorized"])
def test_corrected_numpyro_keeps_full_density_after_rejection(method):
    from numpyro.infer import MCMC, NUTS
    from moasarc.cadence import corrected_nuts

    exact = lambda z: -20 * jnp.sum(z**2)
    kernel = corrected_nuts(NUTS, exact)(
        potential_fn=lambda z: .5 * jnp.sum(z**2), max_tree_depth=3,
        step_size=.6, adapt_step_size=False, adapt_mass_matrix=False,
    )
    sampler = MCMC(kernel, num_warmup=0, num_samples=120, num_chains=2,
                   chain_method=method, progress_bar=False)
    sampler.run(jax.random.PRNGKey(17), init_params=jnp.zeros((2, 1)),
                extra_fields=("exact_logp", "correction_accepted", "potential_energy"))
    z = np.asarray(sampler.get_samples(group_by_chain=True))[:, :, 0]
    fields = sampler.get_extra_fields(group_by_chain=True)
    assert np.any(~fields["correction_accepted"]) and np.any(np.diff(z, axis=1))
    np.testing.assert_allclose(fields["exact_logp"], -20 * z**2, atol=1e-10)
    np.testing.assert_allclose(fields["potential_energy"], .5 * z**2, atol=1e-10)


def test_default_nuts_selects_nodes_and_off_keeps_full_target():
    import moasarc as m

    t = np.linspace(.1, .2, 128)
    data = LightCurveData(t, 2+t, np.ones_like(t)*.1, name="I")
    model = m.BayesModel(event=m.Event().add(data), engine="lcbinint", microlensing=m.MicrolensModel())
    model.prior("t0", m.Normal(0., .01))
    for name, value in dict(tE=1., u0=.6, q=.1, s=1.2, alpha=.3, rho=.005).items():
        model.fixed(name, value)
    model.likelihood("profile")
    options = dict(num_warmup=5, num_samples=5, num_chains=1, max_retries=0,
                   max_tree_depth=2, progress_bar=False)
    result = model.inference.nuts(**options)
    info = result.diagnostics["cadence"]
    assert info["mode"] == "interpolated" and info["nodes"]["I"] < len(t)
    target = result.attempts[-1].target
    expected = [target.log_density(z) for z in result.sampler_positions[0]]
    np.testing.assert_allclose(result.extra_fields["exact_logp"][0], expected)
    full = model.inference.nuts(**options, cadence="off")
    assert full.diagnostics["cadence"]["mode"] == "full"


def test_sparse_observations_report_full_target_fallback():
    import moasarc as m
    from moasarc.cadence import auto_cadence

    time = np.arange(12, dtype=float)
    data = LightCurveData(time, np.ones(12), np.ones(12), name="I")
    model = m.BayesModel(event=m.Event().add(data), engine="lcbinint", microlensing=m.MicrolensModel())
    model.prior("t0", m.Normal(0., .01))
    for name, value in dict(tE=1., u0=.6, q=.1, s=1.2, alpha=.3, rho=.005).items():
        model.fixed(name, value)
    model.likelihood("profile")
    target = model.compile()
    proposal, report = auto_cadence(target, target.initial_position[None, :], None, 0)
    assert proposal is None and report["reason"] == "little compression"
    assert report["observations"] == report["nodes"] == {"I": 12}
