"""Fixed multiscale Student-t mixture reference density q0 (plan 3.2-3.4).

Pure numpy/scipy: no dependency on moasarc.Model or pocomc, so this can be
reused independently of any particular sampling backend.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_t


class StudentTMixture:
    """Multiscale Student-t mixture, all components centered at ``center``.

    Component ``k`` has diagonal scale ``base_scale * scales[k]``. A mandatory
    cover component with its own (larger) diagonal scale and weight
    ``cover_weight`` is always appended, guaranteeing ``q0(u) > 0`` wherever
    the target has support (plan 2.4, 3.4). ``cover_weight`` is not a derived
    quantity -- it is a tunable, benchmarkable constructor argument.
    """

    def __init__(
        self,
        center,
        scales=(1.0, 3.0, 10.0),
        weights=None,
        *,
        df=5.0,
        base_scale=None,
        cover_scale=None,
        cover_weight=0.05,
    ):
        center = np.asarray(center, dtype=float).reshape(-1)
        dim = center.shape[0]

        scales = np.asarray(scales, dtype=float).reshape(-1)
        if scales.size == 0:
            raise ValueError("scales must be a non-empty sequence")

        if weights is None:
            weights = np.full(scales.shape, 1.0 / scales.size)
        else:
            weights = np.asarray(weights, dtype=float).reshape(-1)
            if weights.shape != scales.shape:
                raise ValueError("weights must have the same length as scales")

        if not 0.0 < cover_weight < 1.0:
            raise ValueError("cover_weight must lie in (0, 1)")

        if base_scale is None:
            base_scale = np.ones(dim)
        else:
            base_scale = np.broadcast_to(np.asarray(base_scale, dtype=float), (dim,)).copy()

        if cover_scale is None:
            # A cover well outside the widest seed component (plan 3.4: "broad
            # Student-t mixture centered at the optimum" is one valid choice).
            cover_scale = base_scale * (10.0 * scales.max())
        else:
            cover_scale = np.broadcast_to(np.asarray(cover_scale, dtype=float), (dim,)).copy()

        self.dim = dim
        self.center = center
        self.df = float(df)

        seed_weights = weights / weights.sum() * (1.0 - cover_weight)
        self._weights = np.concatenate([seed_weights, [cover_weight]])
        self._diag_scales = [base_scale * s for s in scales] + [cover_scale]
        self._log_weights = np.log(self._weights)

    def log_prob(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=float))
        component_log_probs = np.stack(
            [
                log_weight + multivariate_t.logpdf(u, loc=self.center, shape=np.diag(diag_scale**2), df=self.df)
                for log_weight, diag_scale in zip(self._log_weights, self._diag_scales)
            ],
            axis=0,
        )
        return logsumexp(component_log_probs, axis=0)

    def sample(self, size, rng=None):
        generator = np.random.default_rng() if rng is None else rng
        size = int(size)
        component = generator.choice(len(self._weights), size=size, p=self._weights)
        out = np.empty((size, self.dim))
        for k, diag_scale in enumerate(self._diag_scales):
            mask = component == k
            n = int(mask.sum())
            if n == 0:
                continue
            z = generator.standard_normal(size=(n, self.dim))
            chi2 = generator.chisquare(self.df, size=n)
            out[mask] = self.center + diag_scale * z * np.sqrt(self.df / chi2)[:, None]
        return out


__all__ = ["StudentTMixture"]
