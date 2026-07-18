"""pocoMC adapter for LAPS-SMC (plan section 4.1, steps note Phase 3).

The mapping onto pocoMC's vocabulary is the crux of LAPS:

- pocoMC's ``prior`` slot receives the *reference* density ``q0`` (e.g. a
  :class:`moasarc.laps.StudentTMixture`), not the scientific prior.
- pocoMC's ``likelihood`` slot receives the *bridge factor*
  ``log gamma_star(u) - log q0(u)``, where ``gamma_star`` is the full
  un-normalized target already computed by ``Model.log_prob`` (physical
  likelihood + scientific prior + transform Jacobians).

pocoMC then anneals ``q0(u)^(1-beta) * gamma_star(u)^beta`` internally, so at
``beta = 1`` the particles follow the exact target regardless of ``q0`` (plan
section 2.4).  Neither ``c(u)`` nor ``q0/L`` is ever formed explicitly; only
the two log densities are evaluated and subtracted.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ReferencePrior", "build_bridge_factor", "run_laps_smc"]

# Labels under which Model records physical-likelihood terms in
# log_prob_components: "light_curve_likelihood" for Model.likelihood("gaussian")
# style terms, "likelihood" for custom callables.
_LIKELIHOOD_LABELS = ("likelihood", "light_curve_likelihood")


class ReferencePrior:
    """Adapt a LAPS reference density to pocoMC's ``prior=`` protocol.

    pocomc 1.2.6 requires ``dim``, ``bounds`` (shape ``(dim, 2)``),
    ``logpdf(x_batch) -> (n,)`` and ``rvs(size) -> (size, dim)``.  Any object
    with ``dim``/``sample(size, ...)``/``log_prob(u_batch)`` (the
    ``ReferenceDensity`` protocol used by :class:`StudentTMixture`) works.

    Bounds are ``(-inf, inf)`` on purpose: the reference lives in the
    unconstrained-ish optimizer space ``u``, and ``Model.log_prob`` already
    returns ``-inf`` outside its own box, so letting pocoMC apply a second
    bounded transform would double-count the geometry (plan section 13,
    "double transform" risk).  With infinite bounds pocoMC only standardizes
    coordinates affinely.
    """

    def __init__(self, reference):
        self.reference = reference
        self.dim = int(reference.dim)
        self.bounds = np.tile(np.array([-np.inf, np.inf]), (self.dim, 1))

    def rvs(self, size=1):
        return np.asarray(self.reference.sample(int(size)), dtype=float)

    def logpdf(self, x):
        return np.asarray(self.reference.log_prob(x), dtype=float)


def build_bridge_factor(model, reference):
    """Return ``log_bridge(u) = model.log_prob(u) - reference.log_prob(u)``.

    This is the pseudo-log-likelihood handed to pocoMC.  The callable accepts
    either a single point (1-D array, returns ``float``; the path pocoMC uses
    with ``vectorize=False``) or a batch (2-D array, returns ``(n,)``; the
    ``vectorize=True`` path).

    Points rejected by the model (guards, out-of-bounds priors) have
    ``model.log_prob == -inf`` and map to a ``-inf`` bridge factor directly,
    never to ``nan`` via ``-inf - (-inf)`` style arithmetic.
    """

    def log_bridge_factor(u):
        u = np.asarray(u, dtype=float)
        if u.ndim == 1:
            log_target = float(model.log_prob(u))
            if log_target == -np.inf:
                return -np.inf
            log_reference = float(np.reshape(reference.log_prob(u), (-1,))[0])
            return log_target - log_reference
        log_target = np.asarray(model.log_prob_batch(u), dtype=float)
        out = np.full(log_target.shape, -np.inf)
        accepted = log_target > -np.inf
        if np.any(accepted):
            log_reference = np.asarray(reference.log_prob(u[accepted]), dtype=float)
            out[accepted] = log_target[accepted] - log_reference
        return out

    return log_bridge_factor


def run_laps_smc(
    model,
    reference,
    *,
    n_total=4096,
    n_evidence=0,
    progress=False,
    **pocomc_kwargs,
):
    """Run pocoMC from the reference ``q0`` to the model's full target.

    ``pocomc_kwargs`` are forwarded to ``pocomc.Sampler`` (``n_effective``,
    ``n_active``, ``random_state``, ``precondition``, ...).  ``vectorize``
    defaults to ``True`` so the bridge factor is evaluated through
    ``Model.log_prob_batch``.  ``n_total``/``n_evidence``/``progress`` are
    forwarded to ``Sampler.run``.

    Returns a dict with the sampler, the (importance-weighted) posterior
    particles, and per-particle log-density pieces recomputed via
    ``Model.log_prob_components`` (plan section 4.2: pocoMC's own ``logp`` is
    ``log q0``, *not* the scientific prior, so the physically meaningful
    decomposition must be rebuilt after the run):

    ``samples``, ``weights``, ``log_likelihood``, ``log_scientific_prior``,
    ``log_reference``, ``log_target``, ``log_prob_components`` (dict of
    per-label arrays), ``sampler``.
    """
    import pocomc

    sampler_kwargs = {"vectorize": True}
    sampler_kwargs.update(pocomc_kwargs)
    sampler = pocomc.Sampler(
        prior=ReferencePrior(reference),
        likelihood=build_bridge_factor(model, reference),
        **sampler_kwargs,
    )
    sampler.run(n_total=int(n_total), n_evidence=int(n_evidence), progress=progress)

    samples, weights, _, _ = sampler.posterior()
    samples = np.asarray(samples, dtype=float)
    weights = np.asarray(weights, dtype=float)

    per_particle = [model.log_prob_components(theta) for theta in samples]
    labels = sorted({label for row in per_particle for label in row})
    components = {
        label: np.array([row.get(label, 0.0) for row in per_particle])
        for label in labels
    }
    log_target = components.pop("total")
    log_reference = np.asarray(reference.log_prob(samples), dtype=float)
    log_likelihood = np.zeros(len(samples))
    for label in _LIKELIHOOD_LABELS:
        if label in components:
            log_likelihood = log_likelihood + components[label]
    log_scientific_prior = log_target - log_likelihood

    return {
        "sampler": sampler,
        "samples": samples,
        "weights": weights,
        "log_likelihood": log_likelihood,
        "log_scientific_prior": log_scientific_prior,
        "log_reference": log_reference,
        "log_target": log_target,
        "log_prob_components": components,
    }
