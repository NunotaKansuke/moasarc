"""Likelihood-adaptive references for LAPS pre-runs.

The objects in this module deliberately have no dependency on a sampler or on
the production driver.  They construct a density for the light-curve block
from one best-fit point and a callable returning chi-square.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np


_LOG_2PI = float(np.log(2.0 * np.pi))
LIGHTCURVE_PARAMETER_NAMES = ("t_0", "t_E", "u_0", "rho", "q", "s", "alpha", "pi_E_N", "pi_E_E")


def _logsumexp(values, axis=None):
    values = np.asarray(values, dtype=float)
    maximum = np.max(values, axis=axis, keepdims=True)
    result = maximum + np.log(np.sum(np.exp(values - maximum), axis=axis, keepdims=True))
    return np.squeeze(result, axis=axis)


def _as_rows(y, dimension):
    rows = np.asarray(y, dtype=float)
    one = rows.ndim == 1
    if one:
        rows = rows[None, :]
    if rows.ndim != 2 or rows.shape[1] != dimension:
        raise ValueError(f"expected points with shape (n, {dimension})")
    return rows, one


@dataclass(frozen=True)
class ShellFlowConfig:
    """Controls for the adaptive pre-run; no coordinate scatter is required."""

    seed: int = 0
    max_shells: int = 6
    proposals_per_shell: int = 2500
    min_shell_points: int = 80
    student_df: float = 5.0
    explore_fraction: float = 0.20
    neighbor_fraction: float = 0.20
    tail_fraction: float = 0.03
    tail_scale: float = 3.0
    outer_weight_floor: float = 0.01
    mass_fraction_tolerance: float = 2.0e-3
    consecutive_small_mass: int = 2
    regularization: float = 1.0e-8


@dataclass
class ShellDiagnostic:
    lower: float
    upper: float
    proposals: int
    finite: int
    accepted: int
    acceptance_rate: float
    flow_points: int
    validation_log_prob: float
    effective_sample_size: float
    volume: float
    posterior_mass: float
    weight: float = 0.0


class AffineFlow:
    """A normalized affine normalizing flow with a Gaussian base density."""

    def __init__(self, mean, factor):
        self.mean = np.asarray(mean, dtype=float)
        self.factor = np.asarray(factor, dtype=float)
        self.dimension = len(self.mean)
        self._log_det = float(np.sum(np.log(np.diag(self.factor))))

    @classmethod
    def fit(cls, points, regularization=1.0e-8):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or len(points) < 2:
            raise ValueError("an affine flow needs at least two training points")
        mean = np.mean(points, axis=0)
        covariance = np.cov(points, rowvar=False, bias=False)
        covariance = np.atleast_2d(covariance)
        scale = max(float(np.max(np.diag(covariance))), 1.0)
        covariance += np.eye(points.shape[1]) * regularization * scale
        return cls(mean, _stable_cholesky(covariance))

    def sample(self, n, rng):
        return self.mean + rng.normal(size=(int(n), self.dimension)) @ self.factor.T

    def log_prob(self, y):
        rows, one = _as_rows(y, self.dimension)
        latent = np.linalg.solve(self.factor, (rows - self.mean).T).T
        result = -0.5 * (self.dimension * _LOG_2PI + np.sum(latent * latent, axis=1)) - self._log_det
        return float(result[0]) if one else result


class StudentTReference:
    """Multivariate Student-t component used for exploration and safe tails."""

    def __init__(self, mean, factor, df=5.0):
        self.mean = np.asarray(mean, dtype=float)
        self.factor = np.asarray(factor, dtype=float)
        self.dimension = len(self.mean)
        self.df = float(df)
        self._log_det = float(np.sum(np.log(np.diag(self.factor))))
        self._normalization = (math.lgamma((self.df + self.dimension) / 2.0)
                               - math.lgamma(self.df / 2.0)
                               - 0.5 * self.dimension * np.log(self.df * np.pi) - self._log_det)

    def sample(self, n, rng):
        n = int(n)
        scale = np.sqrt(rng.chisquare(self.df, size=n) / self.df)
        return self.mean + (rng.normal(size=(n, self.dimension)) @ self.factor.T) / scale[:, None]

    def log_prob(self, y):
        rows, one = _as_rows(y, self.dimension)
        latent = np.linalg.solve(self.factor, (rows - self.mean).T).T
        result = self._normalization - 0.5 * (self.df + self.dimension) * np.log1p(np.sum(latent * latent, axis=1) / self.df)
        return float(result[0]) if one else result


class ShellFlowReference:
    """A shell-flow mixture implementing the standalone ``q_Y(y)`` API."""

    def __init__(self, flows, weights, tail, tail_fraction, diagnostics, whitening, center, config, parameter_names=None):
        self.flows = tuple(flows)
        self.weights = np.asarray(weights, dtype=float)
        self.tail = tail
        self.tail_fraction = float(tail_fraction)
        self.diagnostics = tuple(diagnostics)
        self.whitening = np.asarray(whitening, dtype=float)
        self.center = np.asarray(center, dtype=float)
        self.config = config
        self.dimension = len(self.center)
        self.parameter_names = tuple(parameter_names or (LIGHTCURVE_PARAMETER_NAMES if self.dimension == 9 else
                                                         tuple(f"y_{index}" for index in range(self.dimension))))

    def sample(self, n, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        n = int(n)
        choices = rng.choice(len(self.flows) + 1, size=n,
                             p=np.r_[self.weights * (1.0 - self.tail_fraction), self.tail_fraction])
        result = np.empty((n, self.dimension))
        for index, flow in enumerate(self.flows):
            selected = choices == index
            result[selected] = flow.sample(np.count_nonzero(selected), rng)
        selected = choices == len(self.flows)
        result[selected] = self.tail.sample(np.count_nonzero(selected), rng)
        return result

    def log_prob(self, y):
        rows, one = _as_rows(y, self.dimension)
        pieces = [np.log(1.0 - self.tail_fraction) + np.log(weight) + flow.log_prob(rows)
                  for weight, flow in zip(self.weights, self.flows)]
        pieces.append(np.log(self.tail_fraction) + self.tail.log_prob(rows))
        value = _logsumexp(np.stack(pieces), axis=0)
        return float(value[0]) if one else value

    def save(self, path):
        """Save a portable, sampler-independent reference component."""
        path = Path(path)
        payload = {
            "center": self.center, "whitening": self.whitening, "weights": self.weights,
            "tail_mean": self.tail.mean, "tail_factor": self.tail.factor,
            "tail_df": np.asarray(self.tail.df), "tail_fraction": np.asarray(self.tail_fraction),
            "parameter_names": np.asarray(self.parameter_names),
        }
        for index, flow in enumerate(self.flows):
            payload[f"mean_{index}"] = flow.mean
            payload[f"factor_{index}"] = flow.factor
        np.savez_compressed(path, **payload)
        path.with_suffix(path.suffix + ".json").write_text(json.dumps({
            "config": asdict(self.config), "diagnostics": [asdict(item) for item in self.diagnostics],
        }, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = np.load(path)
        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        indices = sorted(int(key.split("_")[1]) for key in data.files if key.startswith("mean_"))
        flows = [AffineFlow(data[f"mean_{index}"], data[f"factor_{index}"]) for index in indices]
        tail = StudentTReference(data["tail_mean"], data["tail_factor"], float(data["tail_df"]))
        diagnostics = [ShellDiagnostic(**item) for item in metadata["diagnostics"]]
        names = tuple(str(item) for item in data["parameter_names"]) if "parameter_names" in data else None
        return cls(flows, data["weights"], tail, float(data["tail_fraction"]), diagnostics,
                   data["whitening"], data["center"], ShellFlowConfig(**metadata["config"]), names)


def build_lightcurve_reference(chi2, y0, *, config=None, parameter_names=None):
    """Build ``q_Y`` from a best-fit point and a chi-square callable.

    ``chi2`` may accept one row or a batch of rows.  Non-finite evaluations are
    treated as outside numerical/physical support.  Coordinates are deliberately
    the caller's light-curve coordinates: gamma/orbit coordinates are not added.
    """
    config = ShellFlowConfig() if config is None else config
    y0 = np.asarray(y0, dtype=float)
    if y0.ndim != 1 or not len(y0) or not np.all(np.isfinite(y0)):
        raise ValueError("y0 must be a finite one-dimensional best-fit point")
    if parameter_names is not None and len(parameter_names) != len(y0):
        raise ValueError("parameter_names must match y0")
    base = _evaluate(chi2, y0[None, :])[0]
    if not np.isfinite(base):
        raise ValueError("chi2(y0) must be finite")
    rng = np.random.default_rng(config.seed)
    whitening = _local_whitening(chi2, y0, base, config.regularization)
    dimension = len(y0)
    # The first radius is dimension-aware (a chi-square quantile approximation),
    # not a hand-selected global shell constant.
    upper = max(2.0, dimension + 2.0 * np.sqrt(2.0 * dimension))
    lower = 0.0
    flows, diagnostics, shell_points = [], [], []
    small_mass_rounds = 0

    for shell in range(config.max_shells):
        explore = StudentTReference(y0, whitening * np.sqrt(upper / dimension), config.student_df)
        if flows:
            flow = flows[-1]
            target_radius = np.sqrt((lower + upper) / max(2.0 * dimension, 1.0))
            candidates_flow, expanded_flow = _outward_flow_samples(flow, y0, target_radius, config.proposals_per_shell, rng)
            n_flow = int(round((1.0 - config.explore_fraction) * config.proposals_per_shell))
            candidates = np.vstack((candidates_flow[:n_flow], explore.sample(config.proposals_per_shell - n_flow, rng)))
            proposal_log = _logsumexp(np.stack((
                np.log(1.0 - config.explore_fraction) + expanded_flow.log_prob(candidates),
                np.log(config.explore_fraction) + explore.log_prob(candidates),
            )), axis=0)
        else:
            candidates = explore.sample(config.proposals_per_shell, rng)
            proposal_log = explore.log_prob(candidates)
        values = _evaluate(chi2, candidates)
        delta = values - base
        finite = np.isfinite(delta)
        accepted = finite & (delta >= lower) & (delta < upper)
        points = candidates[accepted]
        # Sharp caustics can make a finite-difference curvature optimistic in
        # a non-quadratic direction.  Contract automatically until the first
        # shell is populated; this is a likelihood-driven scale calibration,
        # not a user-provided walker scatter.
        if shell == 0 and len(points) < config.min_shell_points:
            for contraction in (0.5, 0.2, 0.08, 0.02, 0.005):
                contracted = StudentTReference(
                    y0, whitening * np.sqrt(upper / dimension) * contraction, config.student_df
                )
                extra = contracted.sample(config.proposals_per_shell, rng)
                extra_values = _evaluate(chi2, extra)
                candidates = np.vstack((candidates, extra))
                values = np.r_[values, extra_values]
                delta = np.r_[delta, extra_values - base]
                proposal_log = np.r_[proposal_log, contracted.log_prob(extra)]
                finite = np.isfinite(delta)
                accepted = finite & (delta >= lower) & (delta < upper)
                points = candidates[accepted]
                if len(points) >= config.min_shell_points:
                    break
        # Retry a sparse shell with a wider local Student-t; still no user scatter.
        if len(points) < config.min_shell_points:
            extra = explore.sample(config.proposals_per_shell, rng)
            extra_values = _evaluate(chi2, extra)
            extra_delta = extra_values - base
            candidates = np.vstack((candidates, extra))
            values = np.r_[values, extra_values]
            delta = np.r_[delta, extra_delta]
            proposal_log = np.r_[proposal_log, explore.log_prob(extra)]
            finite = np.isfinite(delta)
            accepted = finite & (delta >= lower) & (delta < upper)
            points = candidates[accepted]
        if len(points) < 2:
            break
        n_validation = max(1, len(points) // 5)
        fit_points, validation_points = points[:-n_validation], points[-n_validation:]
        if len(fit_points) < 2:
            fit_points, validation_points = points, points
        training = fit_points
        if shell_points:
            previous = shell_points[-1]
            keep = max(1, int(config.neighbor_fraction * len(previous)))
            # Boundary-nearest points overlap adjacent flow training sets.
            nearest = previous[np.argsort(np.abs(_evaluate(chi2, previous) - base - lower))[:keep]]
            training = np.vstack((training, nearest))
        learned = AffineFlow.fit(training, config.regularization)
        flows.append(learned)
        shell_points.append(points)
        indicator = accepted.astype(float)
        importance = indicator * np.exp(np.clip(-proposal_log, -500.0, 500.0))
        volume = float(np.mean(importance))
        mass_terms = importance * np.exp(-0.5 * np.clip(delta, 0.0, 1400.0))
        mass = float(np.mean(mass_terms))
        nonzero = mass_terms[mass_terms > 0.0]
        if len(nonzero):
            normalized = nonzero / np.max(nonzero)
            ess = float(np.sum(normalized) ** 2 / np.sum(normalized ** 2))
        else:
            ess = 0.0
        validation = learned.log_prob(validation_points)
        diagnostics.append(ShellDiagnostic(lower, upper, len(candidates), int(np.count_nonzero(finite)),
            len(points), float(len(points) / len(candidates)), len(training), float(np.mean(validation)), ess, volume, mass))
        cumulative = sum(item.posterior_mass for item in diagnostics)
        small_mass_rounds = small_mass_rounds + 1 if mass <= config.mass_fraction_tolerance * cumulative else 0
        if shell > 0 and small_mass_rounds >= config.consecutive_small_mass:
            break
        acceptance = len(points) / len(candidates)
        # Expand more when the shell is easy to hit, less when it is thin.
        growth = np.clip(1.45 + 2.5 * acceptance, 1.35, 2.25)
        lower, upper = upper, upper * growth

    if not flows:
        finite_delta = delta[np.isfinite(delta)]
        observed = (float(np.min(finite_delta)), float(np.max(finite_delta))) if len(finite_delta) else None
        raise RuntimeError(
            "no finite likelihood shell could be populated from y0 "
            f"(finite={int(np.count_nonzero(np.isfinite(delta)))}/{len(delta)}, "
            f"shell=[{lower}, {upper}), observed_delta={observed})"
        )
    masses = np.asarray([item.posterior_mass for item in diagnostics])
    masses = np.maximum(masses, np.finfo(float).tiny)
    weights = masses / np.sum(masses)
    if len(weights) > 1 and config.outer_weight_floor > 0.0:
        weights[1:] = np.maximum(weights[1:], config.outer_weight_floor)
        weights /= np.sum(weights)
    for diagnostic, weight in zip(diagnostics, weights):
        diagnostic.weight = float(weight)
    tail = StudentTReference(y0, whitening * np.sqrt(upper / dimension) * config.tail_scale, config.student_df)
    return ShellFlowReference(flows, weights, tail, config.tail_fraction, diagnostics, whitening, y0, config,
                              parameter_names)


def _evaluate(chi2, rows):
    rows = np.asarray(rows, dtype=float)
    try:
        result = np.asarray(chi2(rows), dtype=float)
        if result.shape == (len(rows),):
            return result
    except (TypeError, ValueError):
        pass
    return np.asarray([chi2(row) for row in rows], dtype=float)


def _local_whitening(chi2, center, base, regularization):
    dimension = len(center)
    # A raw relative finite-difference step is disastrous for a sharp caustic:
    # for t0~1e4 it can leap hundreds of posterior sigmas.  Calibrate every
    # coordinate from likelihood changes instead, so this remains best-fit-only
    # and does not smuggle in walker/scatter widths.
    step = np.sqrt(np.finfo(float).eps) * np.maximum(np.abs(center), 1.0)
    target_delta = 0.5
    for _ in range(7):
        stencil = []
        for index in range(dimension):
            direction = np.zeros(dimension)
            direction[index] = step[index]
            stencil.extend((center + direction, center - direction))
        values = _evaluate(chi2, np.asarray(stencil)).reshape(dimension, 2)
        delta = np.mean(np.abs(values - base), axis=1)
        usable = np.isfinite(delta) & (delta > 1.0e-12)
        adjustment = np.full(dimension, 0.2)
        adjustment[usable] = np.clip(np.sqrt(target_delta / delta[usable]), 0.2, 5.0)
        step *= adjustment

    # Submit the complete central-difference stencil as one batch.  Apart from
    # making expensive light curves practical, this preserves deterministic
    # ordering for ProcessPoolProblem-backed likelihoods.
    stencil = []
    diagonal_slots = []
    cross_slots = {}
    for i in range(dimension):
        direction = np.zeros(dimension); direction[i] = step[i]
        diagonal_slots.append((len(stencil), len(stencil) + 1))
        stencil.extend((center + direction, center - direction))
    for i in range(dimension):
        for j in range(i):
            ei = np.zeros(dimension); ei[i] = step[i]
            ej = np.zeros(dimension); ej[j] = step[j]
            cross_slots[i, j] = (len(stencil), len(stencil) + 1, len(stencil) + 2, len(stencil) + 3)
            stencil.extend((center + ei + ej, center + ei - ej, center - ei + ej, center - ei - ej))
    values = _evaluate(chi2, np.asarray(stencil))
    hessian = np.zeros((dimension, dimension))
    for i in range(dimension):
        plus, minus = values[list(diagonal_slots[i])]
        hessian[i, i] = (plus - 2.0 * base + minus) / step[i] ** 2
        for j in range(i):
            cross = values[list(cross_slots[i, j])]
            hessian[i, j] = hessian[j, i] = (cross[0] - cross[1] - cross[2] + cross[3]) / (4.0 * step[i] * step[j])
    hessian = 0.5 * (hessian + hessian.T)
    # Work in the auto-calibrated coordinates before eigendecomposition.  The
    # raw y vector mixes Julian dates with 1e-3 mass ratios, making a direct
    # Hessian eigensystem numerically meaningless even when every derivative
    # is finite.
    scaled_hessian = hessian * step[:, None] * step[None, :]
    eigenvalues, vectors = np.linalg.eigh(np.nan_to_num(scaled_hessian, nan=0.0, posinf=0.0, neginf=0.0))
    positive = eigenvalues[eigenvalues > 0.0]
    floor = max(float(np.median(positive)) * regularization if len(positive) else regularization, regularization)
    # chi2 ~= chi2_0 + dx^T H dx; H^-1 is therefore its local delta-chi2 scale.
    scaled_covariance = (vectors * (1.0 / np.maximum(eigenvalues, floor))) @ vectors.T
    covariance = scaled_covariance * step[:, None] * step[None, :]
    return _stable_cholesky(covariance)


def _stable_cholesky(covariance):
    covariance = 0.5 * (covariance + covariance.T)
    jitter = max(float(np.max(np.diag(covariance))), 1.0) * 1.0e-12
    for _ in range(8):
        try:
            return np.linalg.cholesky(covariance + np.eye(len(covariance)) * jitter)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("unable to regularize local covariance")


def _outward_flow_samples(flow, center, radius, n, rng):
    """Sample an explicitly normalized outward affine image of a prior flow."""
    typical_radius = np.sqrt(np.sum((flow.mean - center) ** 2) + np.trace(flow.factor @ flow.factor.T))
    multiplier = max(1.05, radius * np.sqrt(flow.dimension) / max(typical_radius, 1.0e-12))
    expanded = AffineFlow(center + multiplier * (flow.mean - center), multiplier * flow.factor)
    return expanded.sample(n, rng), expanded


__all__ = ["AffineFlow", "LIGHTCURVE_PARAMETER_NAMES", "ShellDiagnostic", "ShellFlowConfig", "ShellFlowReference", "StudentTReference", "build_lightcurve_reference"]
