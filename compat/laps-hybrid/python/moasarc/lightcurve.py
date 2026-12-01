"""Generic light-curve likelihood components.

No backend is imported here.  Any object callable as ``engine(times, params)``
or exposing ``magnification(times, params)`` can be used, including lcbinint,
MulensModel, a JAX implementation, or a remote/batched evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ._moasarc import native as _native


@dataclass(frozen=True)
class Dataset:
    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    name: str = "data"
    metadata: object = None

    def __post_init__(self):
        time = np.asarray(self.time, dtype=float)
        flux = np.asarray(self.flux, dtype=float)
        error = np.asarray(self.flux_err, dtype=float)
        if time.ndim != 1 or flux.ndim != 1 or error.ndim != 1:
            raise ValueError("dataset arrays must be one-dimensional")
        if not (len(time) == len(flux) == len(error)):
            raise ValueError("dataset time, flux, and flux_err lengths must match")
        if len(time) == 0 or np.any(~np.isfinite(error)) or np.any(error <= 0.0):
            raise ValueError("dataset errors must be finite, positive, and non-empty")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "flux", flux)
        object.__setattr__(self, "flux_err", error)
        object.__setattr__(self, "name", str(self.name or "data"))

    @classmethod
    def from_object(cls, value, *, index=0):
        error = getattr(value, "effective_flux_err", None)
        if error is None:
            error = getattr(value, "flux_err")
        return cls(
            getattr(value, "time"),
            getattr(value, "flux"),
            error,
            getattr(value, "name", "") or f"data{index}",
            metadata=value,
        )


def datasets_from(value):
    if isinstance(value, Dataset):
        return [value]
    if hasattr(value, "time") and hasattr(value, "flux"):
        return [Dataset.from_object(value)]
    try:
        rows = list(value)
    except TypeError as exc:
        raise TypeError("data must be a Dataset, dataset-like object, or event iterable") from exc
    return [
        item if isinstance(item, Dataset) else Dataset.from_object(item, index=index)
        for index, item in enumerate(rows)
    ]


class LightCurveLikelihood:
    """Gaussian or Student-t likelihood around a replaceable magnification engine.

    ``flux='fit'`` profiles the source/blend fluxes. ``flux='sample'`` reads
    ``Fs_<dataset>`` and ``Fb_<dataset>`` from the model parameters.
    ``flux='marginalize'`` implements the scale-marginal likelihood used by the
    full-featured lcbinint branch; it is intentionally distinct from fitting.
    """

    def __init__(
        self,
        engine,
        data,
        *,
        distribution="gaussian",
        flux="fit",
        nu=4.0,
    ):
        distribution = str(distribution).lower()
        if distribution not in {"gaussian", "student_t"}:
            raise ValueError("distribution must be 'gaussian' or 'student_t'")
        if flux not in {"fit", "sample", "marginalize"}:
            raise ValueError("flux must be 'fit', 'sample', or 'marginalize'")
        if distribution == "student_t" and flux == "marginalize":
            raise ValueError("Student-t flux marginalization is not supported")
        self.engine = engine
        self.datasets = datasets_from(data)
        self.distribution = distribution
        self.flux_mode = flux
        self.nu = float(nu)
        if not math.isfinite(self.nu) or self.nu <= 0.0:
            raise ValueError("Student-t nu must be finite and positive")

    def _engine_for(self, dataset):
        select = getattr(self.engine, "for_dataset", None)
        return select(dataset) if select is not None else self.engine

    def _magnification(self, dataset, values):
        engine = self._engine_for(dataset)
        fn = getattr(engine, "magnification", None)
        if fn is None:
            fn = engine
        try:
            result = fn(dataset.time, values)
        except TypeError:
            result = fn(dataset.time, **values)
        array = np.asarray(result, dtype=float)
        if array.shape != dataset.time.shape:
            raise ValueError(
                f"magnification engine returned shape {array.shape}; "
                f"expected {dataset.time.shape}"
            )
        return array

    @staticmethod
    def _linear_stats(dataset, magnification):
        weights = 1.0 / np.square(dataset.flux_err)
        sw = float(np.sum(weights))
        swa = float(weights @ magnification)
        swa2 = float(weights @ np.square(magnification))
        swf = float(weights @ dataset.flux)
        swaf = float(weights @ (magnification * dataset.flux))
        determinant = swa2 * sw - swa * swa
        if not math.isfinite(determinant) or determinant <= 0.0:
            return None
        fs = (swaf * sw - swa * swf) / determinant
        fb = (swa2 * swf - swa * swaf) / determinant
        residual = dataset.flux - fs * magnification - fb
        chi2 = float(weights @ np.square(residual))
        return fs, fb, chi2, determinant, residual

    def _dataset_result(self, dataset, magnification, values):
        if (
            np.any(~np.isfinite(magnification))
            or np.any(~np.isfinite(dataset.flux))
        ):
            return float("-inf"), None, None, None
        stats = self._linear_stats(dataset, magnification)
        if self.flux_mode == "sample":
            try:
                fs = float(values[f"Fs_{dataset.name}"])
                fb = float(values[f"Fb_{dataset.name}"])
            except KeyError as exc:
                raise KeyError(
                    f"flux='sample' requires Fs_{dataset.name} and Fb_{dataset.name}"
                ) from exc
            residual = dataset.flux - fs * magnification - fb
            chi2 = float(np.sum(np.square(residual / dataset.flux_err)))
            determinant = None if stats is None else stats[3]
        else:
            if stats is None:
                return float("-inf"), None, None, None
            fs, fb, chi2, determinant, residual = stats

        if self.distribution == "gaussian":
            if self.flux_mode == "marginalize":
                dof = len(dataset.time) - 2
                if dof <= 0 or chi2 <= 0.0:
                    return float("-inf"), None, None, None
                value = -0.5 * dof * math.log(chi2) - 0.5 * math.log(determinant)
                variance = chi2 / dof * float(np.sum(1.0 / dataset.flux_err**2)) / determinant
                conditional = {
                    "mean": fs,
                    "scale": math.sqrt(variance),
                    "df": float(dof),
                }
            else:
                value = -0.5 * chi2
                conditional = None
        else:
            standardized = residual / dataset.flux_err
            norm = (
                math.lgamma(0.5 * (self.nu + 1.0))
                - math.lgamma(0.5 * self.nu)
                - 0.5 * math.log(self.nu * math.pi)
            )
            value = float(
                np.sum(
                    norm
                    - np.log(dataset.flux_err)
                    - 0.5 * (self.nu + 1.0)
                    * np.log1p(np.square(standardized) / self.nu)
                )
            )
            conditional = None
        if not math.isfinite(value):
            return float("-inf"), None, None, None
        return value, {"Fs": fs, "Fb": fb}, conditional, residual / dataset.flux_err

    def evaluate(self, values, context=None):
        total = 0.0
        fluxes = {}
        conditionals = {}
        residuals = []
        for dataset in self.datasets:
            try:
                magnification = self._magnification(dataset, values)
            except (FloatingPointError, OverflowError):
                return float("-inf")
            value, flux, conditional, residual = self._dataset_result(
                dataset, magnification, values
            )
            total += value
            if not math.isfinite(total):
                return float(total)
            fluxes[dataset.name] = flux
            if conditional is not None:
                conditionals[dataset.name] = conditional
            residuals.append(residual)
        if context is not None:
            context.artifacts["fluxes"] = fluxes
            context.artifacts["conditionals"] = conditionals
            context.artifacts["flux_mode"] = self.flux_mode
            context.artifacts["residuals"] = residuals
        return float(total)

    def evaluate_batch(self, values, contexts=None):
        if contexts is None:
            contexts = [None] * len(values)
        totals = np.zeros(len(values), dtype=float)
        flux_rows = [{} for _ in values]
        conditional_rows = [{} for _ in values]
        for dataset in self.datasets:
            engine = self._engine_for(dataset)
            batch = getattr(engine, "magnification_batch", None)
            fused = getattr(engine, "light_curve_log_likelihood_batch", None)
            if not getattr(
                engine, "supports_fused_light_curve_likelihood", fused is not None
            ):
                fused = None
            source = blend = None
            if self.flux_mode == "sample":
                source = np.asarray(
                    [row[f"Fs_{dataset.name}"] for row in values], dtype=float
                )
                blend = np.asarray(
                    [row[f"Fb_{dataset.name}"] for row in values], dtype=float
                )
            if fused is not None:
                result = fused(
                    dataset.time,
                    dataset.flux,
                    dataset.flux_err,
                    values,
                    self.distribution,
                    self.flux_mode,
                    self.nu,
                    source,
                    blend,
                )
            else:
                if batch is not None:
                    magnifications = np.asarray(
                        batch(dataset.time, values), dtype=float
                    )
                else:
                    # Backend calls are the only unavoidable Python loop for
                    # an engine without a parameter-batch API.
                    magnifications = np.asarray(
                        [self._magnification(dataset, row) for row in values],
                        dtype=float,
                    )
                expected = (len(values), len(dataset.time))
                if magnifications.shape != expected:
                    raise ValueError(
                        f"magnification batch returned shape {magnifications.shape}; "
                        f"expected {expected}"
                    )
                result = _native.light_curve_log_likelihood_batch(
                    magnifications,
                    dataset.flux,
                    dataset.flux_err,
                    self.distribution,
                    self.flux_mode,
                    self.nu,
                    source,
                    blend,
                )
            log_likelihood = np.asarray(result["log_likelihood"])
            source_flux = np.asarray(result["source_flux"])
            blend_flux = np.asarray(result["blend_flux"])
            scales = np.asarray(result["conditional_scale"])
            dfs = np.asarray(result["conditional_df"])
            totals += log_likelihood
            for index in range(len(values)):
                flux_rows[index][dataset.name] = {
                    "Fs": float(source_flux[index]),
                    "Fb": float(blend_flux[index]),
                }
                if np.isfinite(scales[index]):
                    conditional_rows[index][dataset.name] = {
                        "mean": float(source_flux[index]),
                        "scale": float(scales[index]),
                        "df": float(dfs[index]),
                    }
        for index, context in enumerate(contexts):
            if context is not None:
                context.artifacts["fluxes"] = flux_rows[index]
                context.artifacts["conditionals"] = conditional_rows[index]
                context.artifacts["flux_mode"] = self.flux_mode
        return totals.tolist()

    def residuals(self, values, context=None):
        self.evaluate(values, context=context)
        if context is not None and "residuals" in context.artifacts:
            rows = context.artifacts["residuals"]
        else:
            rows = []
            for dataset in self.datasets:
                magnification = self._magnification(dataset, values)
                _, _, _, residual = self._dataset_result(dataset, magnification, values)
                rows.append(residual)
        return np.concatenate(rows).tolist() if rows else []


__all__ = ["Dataset", "LightCurveLikelihood", "datasets_from"]
