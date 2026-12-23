"""Observation-time compression and full-density corrected photometric NUTS."""

from dataclasses import dataclass, replace
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .lightcurve import LightCurveLikelihood
from .obs import Event, LightCurveData


def _blocks(time, signals, errors, tolerance, max_gap=0.12, block_rows=256):
    """Return independent local interpolation blocks in observation order.

    Blocks never span a time gap larger than ``max_gap`` days.  Accuracy is
    set by the tolerance check at the pilots, so a larger ``max_gap`` (or
    ``inf``) lets smooth, sparsely sampled baselines share nodes.  Each
    segment is first cut into ``block_rows`` rows (8 nodes each at least);
    a larger value lets bisection alone place the nodes.
    """

    def refine(rows):
        n = len(rows)
        if n <= 8:
            yield rows, rows, np.eye(n)
            return
        picks = np.rint((1 - np.cos(np.linspace(0, np.pi, 8))) * (n - 1) / 2).astype(
            int
        )
        if len(np.unique(picks)) < 8:
            picks = np.rint(np.linspace(0, n - 1, 8)).astype(int)
        nodes = rows[picks]
        t = time[nodes]
        weights = np.ones((n, 8))
        for j in range(8):
            for k in range(8):
                if j != k:
                    weights[:, j] *= (time[rows] - t[k]) / (t[j] - t[k])
        diff = (signals[:, nodes] @ weights.T - signals[:, rows]) / errors[:, rows]
        if np.max(np.abs(diff)) <= tolerance and np.allclose(
            weights.sum(1), 1, atol=1e-12, rtol=0
        ):
            yield rows, nodes, weights
        else:
            yield from refine(rows[: n // 2])
            yield from refine(rows[n // 2 :])

    order = np.argsort(time, kind="stable")
    gaps = np.diff(time[order])
    for segment in np.split(order, np.flatnonzero((gaps <= 0) | (gaps > max_gap)) + 1):
        for start in range(0, len(segment), block_rows):
            yield from refine(segment[start : start + block_rows])


class _FixedCurve:
    def __init__(self, magnification):
        self._magnification = magnification

    def magnification(self, time, values):
        return self._magnification


class _FixedCurveTerm:
    """Stand-in likelihood term whose curve returns interpolated rows."""

    def __init__(self, data, magnification):
        self.data = data
        self.curve = _FixedCurve(magnification)


class _Band:
    def __init__(self, term, likelihood, pilots, tolerance, max_gap=0.12, block_rows=256):
        data = term.data
        self.name = data.name
        self.data = data
        self.likelihood = likelihood
        self.profile = likelihood.likelihood == "profile"
        self.shared_source = data.name in getattr(likelihood, "shared_source", ())
        self.noise = likelihood.noise
        self.n = len(data)
        # A fitted additive floor makes the per-point weights parameter
        # dependent, so the precomputed Gram factor cannot represent it.
        # Then interpolate the magnification to every exposure and evaluate
        # the original likelihood with the live noise model.
        self.pointwise = bool(
            self.noise.explicit
            and self.noise.config.parameterization != "legacy_scale"
        )
        signals, errors, mags = [], [], []
        for p in pilots:
            mag = np.asarray(term.curve.magnification(data.time, p))
            mags.append(mag)
            error = np.asarray(self.noise.error(data, p))
            if self.profile and not self.shared_source:
                source, _ = likelihood._fitted_flux(mag, data.flux, error**-2)
            else:
                source = p[f"Fs_{data.name}"]
            signals.append(np.asarray(source) * mag)
            errors.append(error)
        # |Fs| / sigma per pilot and row: converts a magnification error into
        # an error in units of sigma (used when bands share nodes).
        self.pilot_weight = np.abs(np.asarray(signals) / np.asarray(mags)) / np.asarray(errors)
        if not (
            np.isfinite(signals).all()
            and np.isfinite(errors).all()
            and np.min(errors) > 0
        ):
            raise ValueError(f"invalid cadence pilot for {data.name}")
        sigma = errors[0] / float(self.scale(pilots[0]))
        self.log_norm = np.log(2 * np.pi * sigma**2).sum()
        nodes, factors, gathers = [], [], []
        row_nodes = np.zeros((self.n, 8), dtype=int)
        row_weights = np.zeros((self.n, 8))
        for rows, picks, w in _blocks(
            data.time, np.asarray(signals), np.asarray(errors), tolerance, max_gap,
            block_rows,
        ):
            offset = len(nodes)
            nodes.extend(picks)
            gathers.append(offset + np.minimum(np.arange(8), len(picks) - 1))
            row_nodes[rows, : len(picks)] = offset + np.arange(len(picks))
            row_weights[rows, : len(picks)] = w
            if self.pointwise:
                continue
            # Square-root form of the local Gram matrix. The last column
            # retains the observed flux including its orthogonal residual.
            design = np.zeros((len(rows), 9))
            design[:, : len(picks)] = w
            design[:, -1] = data.flux[rows]
            r = np.linalg.qr(design / sigma[rows, None], mode="r")
            factors.append(np.pad(r, ((0, 9 - len(r)), (0, 0))))
        self.nodes = np.asarray(nodes)
        self.nodes.setflags(write=False)
        self.gather = jnp.asarray(gathers)
        self.row_nodes = jnp.asarray(row_nodes)
        self.row_weights = jnp.asarray(row_weights)
        if not self.pointwise:
            self.r = jnp.asarray(np.stack(factors))
            self.ones = self.r[:, :, :8].sum(axis=2)

    def pointwise_log_density(self, rows, p):
        """Pointwise Gaussian likelihood from interpolated magnifications at every row."""
        term = _FixedCurveTerm(self.data, rows)
        prediction, observed, error = self.likelihood._prediction(term, p)
        residual = (observed - prediction.flux) / error
        return -0.5 * jnp.sum(residual**2 + jnp.log(2.0 * jnp.pi * error**2))

    def scale(self, values):
        if not self.noise.explicit:
            return 1.0
        if self.noise.config.parameterization == "legacy_scale":
            return jnp.exp(values[f"log_k_{self.name}"])
        return values[f"error_scale_{self.name}"]

    def log_density(self, curve, time, p):
        return self.magnification_log_density(curve.magnification(time, p), p)

    def magnification_log_density(self, mag, p):
        if self.pointwise:
            rows = jnp.sum(self.row_weights * mag[self.row_nodes], axis=1)
            return self.pointwise_log_density(rows, p)
        a = jnp.einsum("bij,bj->bi", self.r[:, :, :8], mag[self.gather])
        y = self.r[:, :, -1]
        if self.shared_source:
            source = p[f"Fs_{self.name}"]
            blend = jnp.sum((y - source * a) * self.ones) / jnp.sum(self.ones**2)
        elif self.profile:
            norm = jnp.sum(self.ones**2)
            ma = jnp.sum(a * self.ones) / norm
            my = jnp.sum(y * self.ones) / norm
            ac = a - ma * self.ones
            variance = jnp.sum(ac**2)
            good = variance > jnp.finfo(a.dtype).eps * jnp.maximum(jnp.sum(a * a), 1.0)
            source = jnp.where(
                good,
                jnp.sum(ac * (y - my * self.ones)) / jnp.where(good, variance, 1.0),
                0.0,
            )
            blend = my - source * ma
        else:
            source, blend = p[f"Fs_{self.name}"], p[f"Fb_{self.name}"]
        scale = self.scale(p)
        residual = (source * a + blend * self.ones - y) / scale
        return -0.5 * (jnp.sum(residual**2) + self.log_norm) - self.n * jnp.log(scale)


def auto_cadence(target, positions, covariance, seed):
    """Freeze one proposal shared by the chains in this attempt."""
    model = target.model
    factory = getattr(model, "cadence_proposal", None)
    if factory is not None:
        proposal, report = factory(target)
        for position in positions:
            value, gradient = proposal.value_and_grad(position)
            if not np.isfinite(value) or not np.isfinite(gradient).all():
                raise FloatingPointError("nonfinite custom cadence proposal at chain start")
        return proposal, report
    lc = getattr(model, "_pending_light_curve", None)
    if not isinstance(lc, LightCurveLikelihood) or target.term_labels.count("light_curve_likelihood") != 1:
        return None, {"mode": "full", "reason": "no supported photometric term"}
    observations = {d.name: len(d) for d in lc.data}
    report = {"mode": "full", "observations": observations}
    if max(observations.values(), default=0) <= 8:
        return None, {**report, "nodes": observations, "reason": "too few epochs"}
    pilots = [dict(target.decode(z)) for z in positions]
    if covariance is not None:
        rng = np.random.default_rng(seed)
        scale = np.asarray(covariance)
        lower = np.linalg.cholesky(scale) if scale.ndim == 2 else np.diag(np.sqrt(scale))
        for direction in rng.standard_normal((2, target.dimension)):
            z = positions[0] + lower @ direction
            if np.isfinite(float(target.log_density(z))):
                pilots.append(dict(target.decode(z)))
    # Budget the norm of the pilot flux residual in photometric sigma.
    # This controls proposal accuracy; the MH step still uses the full target.
    tolerance = min(0.01, 0.25 / np.sqrt(sum(observations.values())))
    report["tolerance_sigma"] = float(tolerance)
    try:
        cadence = model.prepare_cadence(pilots, target=target, tolerance=tolerance)
    except (ValueError, FloatingPointError, NotImplementedError) as exc:
        return None, {**report, "reason": f"unavailable interpolation: {exc}"}
    nodes = {b.name: len(b.nodes) for b in cadence.bands}
    report["nodes"] = nodes
    # Leave sparse events on the full target when less than 10% can be saved.
    if sum(nodes.values()) >= .9 * sum(observations.values()):
        return None, {**report, "reason": "little compression"}
    for point in positions:
        value, gradient = cadence.value_and_grad(point)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            return None, {**report, "reason": "nonfinite proposal at chain start"}
    return cadence, {**report, "mode": "interpolated"}


def corrected_nuts(kernel_class, exact_log_density):
    """Wrap a reversible proposal transition in a full-density MH correction."""
    from collections import namedtuple
    from numpyro.infer.hmc import HMCState

    state_type = namedtuple("CorrectedHMCState", (*HMCState._fields, "exact_logp",
                                                  "correction_prob", "correction_accepted"))

    class CorrectedNUTS(kernel_class):
        def init(self, *args, **kwargs):
            state = super().init(*args, **kwargs)
            evaluate = exact_log_density if state.z.ndim == 1 else jax.vmap(exact_log_density)
            exact = evaluate(state.z)
            return state_type(*state, exact, jnp.ones_like(exact), jnp.ones_like(exact, dtype=bool))

        def sample(self, state, model_args, model_kwargs):
            previous = HMCState(*(getattr(state, name) for name in HMCState._fields))
            proposal = super().sample(previous, model_args, model_kwargs)

            def correct(old, new, current):
                key, next_key = jax.random.split(new.rng_key)
                moved = jnp.any(new.z != old.z)
                candidate = jax.lax.cond(moved, exact_log_density, lambda _: current, new.z)
                ratio = (candidate - current) + (new.potential_energy - old.potential_energy)
                prob = jnp.where(jnp.isfinite(candidate), jnp.exp(jnp.minimum(0., ratio)), 0.)
                accept = jax.random.bernoulli(key, prob)
                kept = new._replace(z=jnp.where(accept, new.z, old.z),
                                    z_grad=jnp.where(accept, new.z_grad, old.z_grad),
                                    potential_energy=jnp.where(accept, new.potential_energy, old.potential_energy),
                                    rng_key=next_key)
                return state_type(*kept, jnp.where(accept, candidate, current), prob, accept)

            apply = correct if previous.z.ndim == 1 else jax.vmap(correct)
            return apply(previous, proposal, state.exact_logp)

    return CorrectedNUTS


@dataclass(frozen=True)
class FarFieldProposal:
    """Blend binary and point-lens magnification at the proposal nodes."""

    u_cut: float = 4.0
    width: float = 0.5
    origin: str = "frame"
    transition: str = "smoothstep"

    def __post_init__(self):
        if not all(np.isfinite(x) and x > 0 for x in (self.u_cut, self.width)):
            raise ValueError("u_cut and width must be finite and positive")
        if self.transition not in {"smoothstep", "sigmoid"}:
            raise ValueError("transition must be smoothstep or sigmoid")
        if self.origin not in {"frame", "cm_plus", "cm_minus", "primary_plus", "primary_minus"}:
            raise ValueError("unknown far-field origin")

    def magnification(self, term, values):
        time = jnp.asarray(term.data.time)
        geometry = term.curve.geometry
        x, y, _, q, sep = geometry.evaluate(time, *geometry.pack(values))
        offset = 0.0
        if self.origin.startswith("cm_"):
            offset = sep * q / (1 + q)
        elif self.origin.startswith("primary_"):
            offset = sep / (1 + q)
        if self.origin.endswith("_minus"):
            offset = -offset
        squared = (x - offset)**2 + y**2
        if self.transition == "sigmoid":
            # OB171630's soft switch. At exact alignment the PSPL term
            # is singular, so use the binary solution there.
            aligned = squared == 0
            u = jnp.sqrt(jnp.where(aligned, 1.0, squared))
            pspl = (u**2 + 2) / (u * jnp.sqrt(u**2 + 4))
            weight = jnp.where(aligned, 0.0, jax.nn.sigmoid((u - self.u_cut) / self.width))
            binary = term.curve.magnification(time, values)
            return binary + weight * (pspl - binary)
        # Confine the PSPL approximation to the wings. The smoothstep
        # has zero first derivative at both ends of the transition.
        u = jnp.sqrt(jnp.maximum(squared, self.u_cut**2))
        t = jnp.clip((u - self.u_cut) / self.width, 0., 1.)
        weight = t**2 * (3 - 2*t)
        pspl = (u**2 + 2) / (u * jnp.sqrt(u**2 + 4))
        def blended():
            binary = term.curve.magnification(time, values)
            return binary + weight * (pspl - binary)

        return jax.lax.cond(jnp.all(t >= 1), lambda: pspl, blended)


class PhotometricCadence:
    """One frozen proposal for a compiled target and its identical sampler chart."""

    def __init__(
        self, model, pilots, tolerance, compile_options, proposal_engine=None,
        proposal_numerics=None, max_gap=0.12, share_nodes=False, block_rows=256, *, target=None, farfield=None, initialization="manual",
    ):
        lc = model._pending_light_curve
        if not isinstance(lc, LightCurveLikelihood):
            raise ValueError(
                "cadence requires a profile or joint Gaussian photometric likelihood"
            )
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if not max_gap > 0:
            raise ValueError("max_gap must be positive")
        if int(block_rows) != block_rows or block_rows < 8:
            raise ValueError("block_rows must be an integer >= 8")
        block_rows = int(block_rows)
        from .target import CompiledTarget
        if target is not None:
            if not isinstance(target, CompiledTarget) or target.model is not model:
                raise ValueError("target must belong to this model")
            if compile_options:
                raise TypeError("compile options are fixed by the supplied target")
        if farfield is not None and not isinstance(farfield, FarFieldProposal):
            raise TypeError("farfield must be a FarFieldProposal")
        self.full = model.compile(**compile_options) if target is None else target
        initial = dict(self.full.decode(self.full.initial_position))
        if self.full.term_labels.count("light_curve_likelihood") != 1:
            raise ValueError("cadence requires one named photometric likelihood")
        physical_pilots = [initial]
        self.initialization = None
        self.initial_position = self.full.initial_position
        self.preconditioner = None
        if initialization not in {"manual", "local"}:
            raise ValueError("cadence initialization must be manual or local")
        if initialization == "local":
            from ._initial_geometry import prepare_geometry
            from .hmc import AffinePreconditioner

            centre, covariance, self.initialization = prepare_geometry(self.full, self.initial_position)
            self.initial_position = centre
            physical_pilots.append(dict(self.full.decode(centre)))
            if covariance is not None:
                self.preconditioner = AffinePreconditioner.from_inverse_mass_matrix(centre, covariance)
                # Cover nearby trajectories without requiring previous chains.
                rng = np.random.default_rng(0)
                for direction in rng.standard_normal((2, self.full.dimension)):
                    point = self.preconditioner.to_z(direction)
                    if np.isfinite(float(self.full.log_density(point))):
                        physical_pilots.append(dict(self.full.decode(point)))
        for pilot in pilots:
            unknown = set(pilot) - set(initial)
            if unknown:
                raise ValueError(f"unknown cadence pilot parameters: {sorted(unknown)}")
            physical_pilots.append({**initial, **pilot})
        self.bands = tuple(
            _Band(term, lc, physical_pilots, tolerance, max_gap, block_rows)
            for term in lc._terms
        )
        engine = model.engine if proposal_engine is None else proposal_engine
        numerics = model.numerics if proposal_numerics is None else proposal_numerics
        sky = getattr(model.data, "sky", None)

        physics = model.microlensing
        if physics.parallax:
            reference = physics.resolve_reference_observer([term.data for term in lc._terms])
            physics = replace(physics, reference_observer=reference or "earth")

        def curves_at(items, *, full=False):
            """Prepared proposal curves for (data template, times) pairs."""
            event = Event(sky=sky)
            for d, ix in items:
                event.add(LightCurveData(
                    d.time[ix], d.flux[ix], d.flux_err[ix], name=d.name,
                    site=d.site, band=d.band, observatory=d.observatory,
                    limb_darkening=d.limb_darkening, k=d.k, emin=d.emin,
                ))
            out = physics.curves(
                event, engine=model.engine if full else engine,
                numerics=model.numerics if full else numerics,
            )
            for term in out:
                if hasattr(term.curve, "prepare"):
                    term.curve.prepare(initial, times=term.data.time)
            return out

        def node_magnification(term, values):
            if farfield is not None:
                return farfield.magnification(term, values)
            return term.curve.magnification(term.data.time, values)

        self.groups = None
        if share_nodes:
            if not all(b.pointwise for b in self.bands):
                raise ValueError("share_nodes needs the pointwise (fitted-floor) likelihood")
            self.groups = self._share(
                lc._terms, physical_pilots, tolerance, max_gap,
                lambda items: curves_at(items, full=True), block_rows
            )
            terms = curves_at([(g["data"], g["nodes"]) for g in self.groups])
            self.proposal_engines = {
                lc._terms[i].data.name: t.curve.name
                for g, t in zip(self.groups, terms) for i in g["members"]
            }

            def compressed(values):
                total = 0.0
                for g, t in zip(self.groups, terms):
                    mag = node_magnification(t, values)
                    for i, nodes, weights in zip(g["members"], g["row_nodes"], g["row_weights"]):
                        rows = jnp.sum(weights * mag[nodes], axis=1)
                        total = total + self.bands[i].pointwise_log_density(rows, values)
                return total
        else:
            terms = curves_at([(t.data, b.nodes) for t, b in zip(lc._terms, self.bands)])
            self.proposal_engines = {t.data.name: t.curve.name for t in terms}

            def compressed(values):
                return sum(
                    b.magnification_log_density(node_magnification(t, values), values)
                    for b, t in zip(self.bands, terms)
                )

        raw = self.full._build_log_density(
            replacements={"light_curve_likelihood": compressed}
        )
        self.log_density = jax.jit(raw)
        self.value_and_grad = jax.jit(jax.value_and_grad(raw))

    def _share(self, lc_terms, pilots, tolerance, max_gap, curves_at, block_rows=256):
        """Group bands whose magnification curves coincide; one node set per group.

        Candidates share the photometric band and limb darkening; a member
        joins a group only if the group's curve, evaluated at the member's own
        times, reproduces the member's magnification at every pilot (so any
        site-dependent geometry keeps datasets apart).  Nodes are picked on
        the union of the members' observation times with the usual tolerance,
        measured in each row's own |Fs|/sigma.
        """
        from types import SimpleNamespace

        def template(rep, time, flux, flux_err):
            return SimpleNamespace(
                time=time, flux=flux, flux_err=flux_err, name=rep.name, site=rep.site,
                band=rep.band, observatory=rep.observatory,
                limb_darkening=rep.limb_darkening, k=rep.k, emin=rep.emin,
            )

        groups = []
        for i, t in enumerate(lc_terms):
            d = t.data
            own = [np.asarray(t.curve.magnification(d.time, p)) for p in pilots]
            placed = False
            for g in groups:
                rep = lc_terms[g["members"][0]].data
                if (rep.band, repr(rep.limb_darkening)) != (d.band, repr(d.limb_darkening)):
                    continue
                probe = curves_at([(template(rep, d.time, d.flux, d.flux_err),
                                    np.arange(len(d.time)))])[0]
                diff = max(
                    float(np.max(np.abs(np.asarray(probe.curve.magnification(d.time, p)) - a)
                                 * self.bands[i].pilot_weight[k]))
                    for k, (p, a) in enumerate(zip(pilots, own))
                )
                if diff <= 1e-3 * tolerance:
                    g["members"].append(i)
                    placed = True
                    break
            if not placed:
                groups.append(dict(members=[i]))
        for g in groups:
            members = g["members"]
            rep = lc_terms[members[0]].data
            time = np.concatenate([lc_terms[i].data.time for i in members])
            flux = np.concatenate([lc_terms[i].data.flux for i in members])
            err = np.concatenate([lc_terms[i].data.flux_err for i in members])
            weight = np.concatenate([self.bands[i].pilot_weight for i in members], axis=1)
            tu, first, inv = np.unique(time, return_index=True, return_inverse=True)
            tmpl = template(rep, tu, flux[first], err[first])
            curve = curves_at([(tmpl, np.arange(len(tu)))])[0].curve
            signal = np.asarray([np.asarray(curve.magnification(tu, p)) for p in pilots])
            w_u = np.zeros((len(pilots), len(tu)))
            for k in range(len(pilots)):
                np.maximum.at(w_u[k], inv, weight[k])
            w_u = np.maximum(w_u, 1e-300)
            nodes = []
            u_nodes = np.zeros((len(tu), 8), dtype=int)
            u_weights = np.zeros((len(tu), 8))
            for rows, picks, w in _blocks(
                tu, signal, 1.0 / w_u, tolerance, max_gap, block_rows
            ):
                offset = len(nodes)
                nodes.extend(picks)
                u_nodes[rows, : len(picks)] = offset + np.arange(len(picks))
                u_weights[rows, : len(picks)] = w
            g["data"] = tmpl
            g["nodes"] = np.asarray(nodes)
            g["names"] = [lc_terms[i].data.name for i in members]
            starts = np.cumsum([0] + [len(lc_terms[i].data.time) for i in members])
            g["row_nodes"] = [jnp.asarray(u_nodes[inv[a:b]]) for a, b in zip(starts[:-1], starts[1:])]
            g["row_weights"] = [jnp.asarray(u_weights[inv[a:b]]) for a, b in zip(starts[:-1], starts[1:])]
        return groups

    def sample(
        self, *, warmup, draws, seed=0, initial_position=None, progress=None,
        checkpoint=None, checkpoint_every=10, preconditioner=None, **kernel_options,
    ):
        """Single chain. Return post-warmup sampler coordinates and diagnostics.

        ``progress`` appends one line per transition to that path.
        ``checkpoint`` rewrites an ``.npz`` of the draws so far every
        ``checkpoint_every`` saved draws and at the end.
        ``preconditioner`` (:class:`moasarc.hmc.AffinePreconditioner`) runs
        NUTS in ``w`` with ``z = centre + lower @ w``; returned positions are
        always sampler coordinates ``z`` and ``inverse_mass_matrix`` stays in
        ``w`` (the chart NumPyro adapts in).
        """
        from numpyro.infer import NUTS

        if warmup < 0 or draws <= 0:
            raise ValueError("require warmup >= 0 and draws > 0")
        if preconditioner is None and kernel_options.get("inverse_mass_matrix") is None:
            preconditioner = getattr(self, "preconditioner", None)
        approx = lambda z: -self.log_density(z)  # noqa: E731
        to_z = (lambda w: w) if preconditioner is None else preconditioner.to_z
        if preconditioner is not None:
            approx = preconditioner.potential(approx)
        kernel = NUTS(potential_fn=approx, **kernel_options)
        key, correction_key = jax.random.split(jax.random.PRNGKey(seed))
        rng = np.random.default_rng(np.asarray(correction_key))
        initial = (
            getattr(self, "initial_position", self.full.initial_position)
            if initial_position is None else initial_position
        )
        if preconditioner is not None:
            initial = preconditioner.to_w(initial)
        state = kernel.init(
            key, warmup, init_params=jnp.asarray(initial, dtype=jnp.float64)
        )
        step = jax.jit(lambda s: kernel.sample(s, (), {}))
        exact = float(self.full.log_density(to_z(state.z)))
        if not np.isfinite([exact, float(state.potential_energy)]).all():
            raise ValueError("nonfinite initial density")
        rows = []
        for i in range(warmup + draws):
            start = perf_counter()
            proposal = step(state)
            moved = not np.array_equal(proposal.z, state.z)
            candidate = float(self.full.log_density(to_z(proposal.z))) if moved else exact
            ratio = (
                candidate
                - exact
                + float(proposal.potential_energy - state.potential_energy)
            )
            if np.isnan(ratio) or np.isposinf(candidate):
                raise FloatingPointError("undefined full-density correction")
            prob = np.exp(min(0.0, ratio))
            accepted = rng.random() < prob
            if accepted:
                state, exact = proposal, candidate
            else:
                state = proposal._replace(
                    z=state.z,
                    z_grad=state.z_grad,
                    potential_energy=state.potential_energy,
                )
            row = dict(
                position=np.asarray(to_z(np.asarray(state.z))),
                exact_logp=exact,
                approx_logp=-float(state.potential_energy),
                correction_prob=prob,
                accept_stat=float(state.accept_prob),
                step_size=float(state.adapt_state.step_size),
                full_evaluated=moved,
                moved=moved and accepted,
                diverging=bool(state.diverging),
                num_steps=int(state.num_steps),
                wall_s=perf_counter() - start,
            )
            if progress is not None:
                with open(progress, "a") as stream:
                    stream.write(
                        f"{'warmup' if i < warmup else 'sample'} {i + 1}/{warmup + draws}"
                        f" logp={exact:.4f} approx={row['approx_logp']:.4f}"
                        f" corr={prob:.4f} accept={row['accept_stat']:.3f}"
                        f" eps={row['step_size']:.3e} steps={row['num_steps']}"
                        f" div={int(row['diverging'])} moved={int(row['moved'])}"
                        f" wall={row['wall_s']:.1f}s\n"
                    )
            if i >= warmup:
                rows.append(row)
                if checkpoint is not None and (
                    len(rows) % checkpoint_every == 0 or i == warmup + draws - 1
                ):
                    np.savez(
                        checkpoint,
                        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
                        inverse_mass_matrix=np.asarray(
                            state.adapt_state.inverse_mass_matrix
                        ),
                        **({} if preconditioner is None else {
                            f"preconditioner_{k}": v
                            for k, v in preconditioner.metadata().items()
                        }),
                    )
        return {key: np.stack([row[key] for row in rows]) for key in rows[0]}
