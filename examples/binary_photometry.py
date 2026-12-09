"""Fit one binary-lens solution with fixed errors and profiled band fluxes."""
from math import pi

import moasarc as m


def fit(event, candidate, *, t_ref=None, reference_observer="auto", warmup=500, draws=500, chains=2, seed=0):
    """Use event times and t0 in the same units (days) and reference frame."""
    lens = m.MicrolensModel(parallax=t_ref is not None, t_ref=t_ref, reference_observer=reference_observer)
    model = m.BayesModel(event=event, microlensing=lens, engine="lcbinint")
    model.prior("t0", m.Uniform(min(d.time.min() for d in event),
                                max(d.time.max() for d in event)))
    model.prior("tE", m.LogUniform(0.3, 250))
    model.prior("u0", m.Uniform(-1, 1))
    model.prior("alpha", m.Uniform(-pi, pi))
    model.prior("s", m.Uniform(0.5, 2))
    model.prior("q", m.LogUniform(1e-4, 0.1))
    model.prior("rho", m.LogUniform(1e-4, 0.1))
    if t_ref is not None:
        model.uniform_parallax_amplitude(upper=2)
    model.likelihood("profile")
    return model.inference.nuts(init_param=candidate, num_warmup=warmup,
                                num_samples=draws, num_chains=chains, seed=seed,
                                potential_evaluation="inline", progress_bar=False)
