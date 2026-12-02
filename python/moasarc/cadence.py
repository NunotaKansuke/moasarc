"""Observation-time compression and full-density corrected photometric NUTS."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .lightcurve import LightCurveLikelihood
from .obs import Event, LightCurveData


def _blocks(time, signals, errors, tolerance):
    """Return independent local interpolation blocks in observation order."""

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
    for segment in np.split(order, np.flatnonzero((gaps <= 0) | (gaps > 0.12)) + 1):
        for start in range(0, len(segment), 256):
            yield from refine(segment[start : start + 256])


class _Band:
    def __init__(self, term, likelihood, pilots, tolerance):
        data = term.data
        self.name = data.name
        self.profile = likelihood.likelihood == "profile"
        self.noise = likelihood.noise
        self.n = len(data)
        signals, errors = [], []
        for p in pilots:
            mag = np.asarray(term.curve.magnification(data.time, p))
            error = np.asarray(self.noise.error(data, p))
            if self.profile:
                source, _ = likelihood._fitted_flux(mag, data.flux, error**-2)
            else:
                source = p[f"Fs_{data.name}"]
            signals.append(np.asarray(source) * mag)
            errors.append(error)
        if not (
            np.isfinite(signals).all()
            and np.isfinite(errors).all()
            and np.min(errors) > 0
        ):
            raise ValueError(f"invalid cadence pilot for {data.name}")
        # Keep any inferred additive floor at its pilot value in the proposal.
        # Multiplicative noise remains live. The outer MH uses the full noise model.
        sigma = errors[0] / float(self.scale(pilots[0]))
        self.log_norm = np.log(2 * np.pi * sigma**2).sum()
        nodes, factors, gathers = [], [], []
        for rows, picks, w in _blocks(
            data.time, np.asarray(signals), np.asarray(errors), tolerance
        ):
            offset = len(nodes)
            nodes.extend(picks)
            gathers.append(offset + np.minimum(np.arange(8), len(picks) - 1))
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
        self.r = jnp.asarray(np.stack(factors))
        self.ones = self.r[:, :, :8].sum(axis=2)

    def scale(self, values):
        if not self.noise.explicit:
            return 1.0
        if self.noise.config.parameterization == "legacy_scale":
            return jnp.exp(values[f"log_k_{self.name}"])
        return values[f"error_scale_{self.name}"]

    def log_density(self, curve, time, p):
        mag = curve.magnification(time, p)
        a = jnp.einsum("bij,bj->bi", self.r[:, :, :8], mag[self.gather])
        y = self.r[:, :, -1]
        if self.profile:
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


class PhotometricCadence:
    """One frozen proposal for a compiled target and its identical sampler chart."""

    def __init__(self, model, pilots, tolerance, compile_options, proposal_engine=None, proposal_numerics=None):
        lc = model._pending_light_curve
        if not isinstance(lc, LightCurveLikelihood):
            raise ValueError(
                "cadence requires a profile or joint Gaussian photometric likelihood"
            )
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        self.full = model.compile(**compile_options)
        initial = dict(self.full.decode(self.full.initial_position))
        if self.full.term_labels.count("light_curve_likelihood") != 1:
            raise ValueError("cadence requires one named photometric likelihood")
        physical_pilots = [initial]
        for pilot in pilots:
            unknown = set(pilot) - set(initial)
            if unknown:
                raise ValueError(f"unknown cadence pilot parameters: {sorted(unknown)}")
            physical_pilots.append({**initial, **pilot})
        self.bands = tuple(
            _Band(term, lc, physical_pilots, tolerance) for term in lc._terms
        )
        event = Event(sky=getattr(model.data, "sky", None))
        for term, band in zip(lc._terms, self.bands):
            d, ix = term.data, band.nodes
            event.add(
                LightCurveData(
                    d.time[ix],
                    d.flux[ix],
                    d.flux_err[ix],
                    name=d.name,
                    site=d.site,
                    band=d.band,
                    observatory=d.observatory,
                    limb_darkening=d.limb_darkening,
                    k=d.k,
                    emin=d.emin,
                )
            )
        terms = model.microlensing.curves(
            event,
            engine=model.engine if proposal_engine is None else proposal_engine,
            numerics=model.numerics if proposal_numerics is None else proposal_numerics,
        )
        self.proposal_engines = {t.data.name: t.curve.name for t in terms}
        for term in terms:
            if hasattr(term.curve, "prepare"):
                term.curve.prepare(initial, times=term.data.time)

        def compressed(values):
            return sum(
                b.log_density(t.curve, t.data.time, values)
                for b, t in zip(self.bands, terms)
            )

        raw = self.full._build_log_density(
            replacements={"light_curve_likelihood": compressed}
        )
        self.log_density = jax.jit(raw)
        self.value_and_grad = jax.jit(jax.value_and_grad(raw))

    def sample(self, *, warmup, draws, seed=0, initial_position=None, **kernel_options):
        """Single chain. Return post-warmup sampler coordinates and diagnostics."""
        from numpyro.infer import NUTS

        if warmup < 0 or draws <= 0:
            raise ValueError("require warmup >= 0 and draws > 0")
        kernel = NUTS(potential_fn=lambda z: -self.log_density(z), **kernel_options)
        key, correction_key = jax.random.split(jax.random.PRNGKey(seed))
        rng = np.random.default_rng(np.asarray(correction_key))
        initial = (
            self.full.initial_position if initial_position is None else initial_position
        )
        state = kernel.init(
            key, warmup, init_params=jnp.asarray(initial, dtype=jnp.float64)
        )
        step = jax.jit(lambda s: kernel.sample(s, (), {}))
        exact = float(self.full.log_density(state.z))
        if not np.isfinite([exact, float(state.potential_energy)]).all():
            raise ValueError("nonfinite initial density")
        rows = []
        for i in range(warmup + draws):
            start = perf_counter()
            proposal = step(state)
            moved = not np.array_equal(proposal.z, state.z)
            candidate = float(self.full.log_density(proposal.z)) if moved else exact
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
            if i >= warmup:
                rows.append(
                    dict(
                        position=np.asarray(state.z),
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
                )
        return {key: np.stack([row[key] for row in rows]) for key in rows[0]}
