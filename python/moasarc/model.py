"""Bayesian model declarations for moasarc's HMC compiler."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any


@dataclass
class EvaluationContext:
    """Named deterministic values emitted by a functional model component."""

    values: dict[str, Any]
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LightCurvePrediction:
    time: Any
    magnification: Any
    flux: Any
    source_flux: Any
    blend_flux: Any


@dataclass(frozen=True)
class _Parameter:
    name: str
    prior: Any


class _CallableTerm:
    def __init__(self, fn, *, priority, label):
        if not callable(fn):
            raise TypeError(f"{label} must be callable")
        self.fn = fn
        self.priority = int(priority)
        self.label = str(label)


class _ObjectTerm:
    def __init__(self, component, *, priority, label=None):
        self.component = component
        self.priority = int(priority)
        self.label = str(label or type(component).__name__)


class _PhotometryNamespace:
    """Callable per-dataset photometry configuration surface.

    ``model.photometry(reference=...)`` declares the reference dataset and
    seeds every dataset with the default residual-noise behaviour (``k``
    sampled under an improper, scale-invariant prior; jitter off).
    ``model.photometry.k(dataset, prior)`` / ``.jitter(dataset, prior)``
    then override individual datasets -- with ``fix=value`` in place of a
    prior to hold that dataset's parameter fixed instead of sampling it.
    This keeps per-dataset configuration declarative and open to future
    per-dataset knobs (e.g. a source-magnitude relation) without growing
    ``photometry()``'s own keyword surface.
    """

    def __init__(self, model):
        self._model = model

    def __call__(self, *, reference):
        from .photometry import _PhotometricNoise, _SourcePhotometry

        model = self._model
        if model.data is None:
            raise RuntimeError("model.photometry() requires configured Event data")
        if model._likelihood_configured:
            raise RuntimeError(
                "photometry must be configured before the light-curve likelihood"
            )
        if model._photometry_spec is not None:
            raise RuntimeError("photometry has already been configured")
        names = tuple(model.dataset_names)
        source = _SourcePhotometry(reference)
        source.validate(names)
        noise = _PhotometricNoise.defaults(names)
        model._photometry_spec = {"source": source, "noise": noise}
        return model

    def _active_noise(self):
        model = self._model
        spec = model._photometry_spec
        if spec is None:
            raise RuntimeError(
                "call model.photometry(reference='<dataset>') before "
                "model.photometry.k()/.jitter()"
            )
        if model._likelihood_configured:
            raise RuntimeError(
                "photometry must be configured before the light-curve likelihood"
            )
        return spec["noise"]

    def _resolve_dataset(self, dataset):
        names = self._model.dataset_names
        dataset = str(dataset)
        if dataset not in names:
            raise ValueError(
                f"dataset {dataset!r} is not present; choose one of "
                + ", ".join(names)
            )
        return dataset

    def _dataset_data(self, dataset):
        for item in self._model._datasets():
            if item.name == dataset:
                return item
        raise AssertionError(f"dataset {dataset!r} was validated but not found")

    def _sigma_star(self, dataset):
        import numpy as np

        data = self._dataset_data(dataset)
        errs = np.asarray(data.effective_flux_err, dtype=float)
        positive = errs[errs > 0]
        if positive.size == 0:
            raise ValueError(
                f"dataset {dataset!r} has no positive effective_flux_err; "
                "cannot form sigma_star for jitter"
            )
        return math.exp(float(np.mean(np.log(positive))))

    def k(self, dataset, prior=None, *, fix=None):
        """Configure dataset's error-rescale ``k_<dataset>`` parameter.

        Pass a :mod:`moasarc.dist` prior to sample it (default when a
        dataset is never mentioned: ``LogFlat()``), or ``fix=value`` to hold
        it fixed instead -- ``fix=1.0`` is mathematically identical to
        disabling the rescale entirely.
        """

        dataset = self._resolve_dataset(dataset)
        noise = self._active_noise()
        if prior is not None and fix is not None:
            raise ValueError("photometry.k() takes a prior or fix=, not both")
        if fix is not None:
            value = float(fix)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"k fix value for {dataset!r} must be a positive finite number"
                )
            self._model.fixed(f"k_{dataset}", value)
        else:
            from .photometry import _default_k_prior

            noise.set_scale_prior(dataset, prior if prior is not None else _default_k_prior())
        return self._model

    def jitter(self, dataset, prior=None, *, fix=None):
        """Activate dataset's additive noise floor via ``phi_<dataset>``.

        Pass a :mod:`moasarc.dist` prior on ``phi`` to sample it (omit for
        the default ``Uniform(0, pi/2)``, equivalent to a Half-Cauchy(1)
        prior on the floor-to-scale ratio -- see ``docs/core-design.md``
        section 5.5), or ``fix=value`` (radians, in ``[0, pi/2)``) to hold
        it fixed instead.  Datasets never mentioned here get no jitter
        parameter and no additive floor at all.
        """

        dataset = self._resolve_dataset(dataset)
        noise = self._active_noise()
        if prior is not None and fix is not None:
            raise ValueError("photometry.jitter() takes a prior or fix=, not both")
        sigma_star = self._sigma_star(dataset)
        if fix is not None:
            value = float(fix)
            if not (0.0 <= value < math.pi / 2.0):
                raise ValueError(
                    f"jitter fix value for {dataset!r} must be in [0, pi/2)"
                )
            noise.set_jitter_sigma_star(dataset, sigma_star)
            self._model.fixed(f"phi_{dataset}", value)
        else:
            from .photometry import _default_phi_prior

            noise.set_jitter_prior(
                dataset,
                prior if prior is not None else _default_phi_prior(),
                sigma_star=sigma_star,
            )
        return self._model


class BayesModel:
    """A Bayesian model compiled into moasarc-managed HMC charts.

    ``Event`` and ``MicrolensModel`` describe what is observed and how a
    microlensing curve is generated.  This class adds the Bayesian pieces:
    physical parameters, priors, photometry, likelihoods, and
    conditional relations. Scalar support transforms and supported coupled
    microlensing parameterizations are selected at compile/run time by moasarc.
    """

    def __init__(
        self,
        engine=None,
        *,
        light_curve=None,
        event=None,
        data=None,
        event_or_data=None,
        microlensing=None,
        numerics=None,
    ):
        from .engines import Engine
        from .obs import Event
        from .physics import MicrolensModel, Numerics

        if event_or_data is not None:
            if event is not None or data is not None:
                raise TypeError("event_or_data cannot be combined with event or data")
            supplied = event_or_data
        else:
            choices = [item for item in (event, data) if item is not None]
            if len(choices) > 1:
                raise TypeError("provide only one of event or data")
            supplied = choices[0] if choices else None
        if engine is not None and light_curve is not None:
            raise TypeError("provide engine or light_curve, not both")
        if microlensing is not None and not isinstance(microlensing, MicrolensModel):
            raise TypeError(
                "microlensing must be a moasarc.MicrolensModel instance"
            )
        if numerics is not None and not isinstance(numerics, Numerics):
            raise TypeError("numerics must be a moasarc.Numerics instance")

        self.event = supplied if isinstance(supplied, Event) else None
        self.data = supplied
        self.microlensing = microlensing or MicrolensModel()
        self.numerics = numerics or Numerics()
        self.engine = engine if isinstance(engine, Engine) else Engine(engine or "auto")
        self.engine_name = self.engine.name
        self._pending_light_curve = (
            light_curve if light_curve is not None
            else (None if engine is None or isinstance(engine, (str, Engine)) else engine)
        )
        self._parameters: list[_Parameter] = []
        self._fixed: dict[str, Any] = {}
        self._guards = []
        self._terms = []
        self._source_flux_chart = None
        self._photometry_spec = None
        self._likelihood_configured = False
        self._microlensing_curves = None
        self._likelihood_curves = None
        self._galactic_prior_term = None
        self._theta_star_configured = False
        # Kept empty so stale integrations fail explicitly in CompiledTarget.
        self._reparams = []
        self.photometry = _PhotometryNamespace(self)

    @property
    def magnification_engine(self):
        return self._pending_light_curve or self.engine

    def _microlensing_terms(self):
        if self.data is None:
            raise RuntimeError("model predictions require configured Event data")
        if self._microlensing_curves is None:
            self._microlensing_curves = self.microlensing.curves(
                self.data,
                engine=self.engine,
                numerics=self.numerics,
            )
        return self._microlensing_curves

    def _hmc_numerics(self):
        """Contour tolerances used when a curve feeds the HMC likelihood.

        ``predict``/plotting keep the user's ``Numerics`` verbatim; the
        likelihood path hardens any unset tolerance to moasarc's HMC default
        so a loose contour integral cannot silently corrupt the gradient.
        """

        return self.numerics.hardened_for_hmc()

    def _likelihood_terms(self):
        if self._likelihood_curves is None:
            self._likelihood_curves = self.microlensing.curves(
                self.data,
                engine=self.engine,
                numerics=self._hmc_numerics(),
            )
        return self._likelihood_curves

    def predict(self, values):
        """Return deterministic light-curve predictions without compiling HMC."""

        return self.microlensing.predict(
            self.data,
            values,
            curves=self._microlensing_terms(),
        )

    def theta_star(self, relation=None, *, name="theta_star"):
        """Add a sampled angular source radius and a supplied relation.

        ``theta_star`` is not assigned an independent user prior.  Instead,
        moasarc samples the positive physical quantity and adds the conditional
        density ``p(theta_star | Fs)`` supplied by the selected relation.  The
        relation is explicit so dataset-specific calibration and dereddening
        cannot be silently guessed.  A callable relation receives a mapping
        keyed by the exact :class:`LightCurveData` names and returns
        ``(log_centre, log_sigma)`` in natural-log space.

        The method also works as a decorator::

            @model.theta_star
            def relation(source_flux):
                return log_centre, log_sigma
        """

        from .photometry import _SourcePhotometry
        from .dist import LogFlat
        from .theta import _ThetaStarTerm, resolve_theta_star_relation

        if self.data is None:
            raise RuntimeError("model.theta_star() requires configured Event data")
        photometry = self._photometry_spec
        if photometry is None or not isinstance(
            photometry.get("source"), _SourcePhotometry
        ):
            raise RuntimeError(
                "model.theta_star() requires model.photometry(reference='<dataset>') "
                "before the Gaussian joint likelihood"
            )
        selected = resolve_theta_star_relation(relation)
        name = str(name)
        if name in self._fixed:
            raise ValueError(f"theta-star parameter {name!r} is fixed")
        if name in self.param_names:
            raise ValueError(
                f"theta-star parameter {name!r} is managed by moasarc; do not "
                "declare a separate prior with model.prior()"
            )
        if any(
            getattr(term.component, "name", None) == name
            for term in self._terms
            if getattr(term, "component", None) is not None
        ):
            raise ValueError(f"duplicate theta-star relation {name!r}")

        # LogFlat is an internal positive support measure.  Its -log(theta)
        # density cancels the log-coordinate Jacobian; the relation term below
        # supplies the Normal density in log(theta), yielding the intended
        # physical-space log-normal conditional distribution.
        self.prior(name, LogFlat())
        component = _ThetaStarTerm(
            selected,
            name=name,
            dataset_names=self.dataset_names,
        )
        self._terms.append(
            _ObjectTerm(component, priority=110, label="theta_star_relation")
        )
        self._theta_star_configured = True
        return relation if callable(relation) else self

    def engine_diagnostics(self, *, reset=False):
        component = self._pending_light_curve
        diagnostics = getattr(component, "diagnostics", None)
        if diagnostics is not None:
            return diagnostics(reset=reset)
        if self.data is not None:
            return self.microlensing.diagnostics(self.data, engine=self.engine)
        return {}

    @property
    def dataset_names(self):
        if self.data is None:
            return []
        if self.event is not None:
            return [dataset.name for dataset in self.event]
        if hasattr(self.data, "name"):
            return [str(self.data.name)]
        try:
            return [str(item.name) for item in self.data]
        except TypeError:
            return []

    def _datasets(self):
        if self.data is None:
            return []
        if self.event is not None:
            return list(self.event)
        if hasattr(self.data, "name"):
            return [self.data]
        try:
            return list(self.data)
        except TypeError:
            return []

    def prior(self, name, prior=None, *, transform=None):
        """Declare one sampled physical parameter and its prior measure.

        The user supplies the physical name and prior distribution.  Support
        transforms and coupled HMC coordinates remain an internal compiler
        decision; this method does not configure parameterization.
        """

        name = str(name)
        if prior is None:
            raise ValueError(f"model.prior({name!r}) requires an explicit distribution")
        if transform is not None:
            raise TypeError(
                "parameter transforms are managed by moasarc's HMC "
                "parameterization; declare the physical prior only"
            )
        if name == "flux_all":
            raise AttributeError(
                "flux_all was removed: call model.photometry(reference=...) and then "
                "model.likelihood('gaussian')"
            )
        if name in self._fixed or any(item.name == name for item in self._parameters):
            raise ValueError(f"duplicate parameter {name!r}")
        if not hasattr(prior, "bounds") or not hasattr(prior, "jax_log_prob"):
            raise TypeError("prior must implement bounds() and jax_log_prob()")
        self._parameters.append(_Parameter(name, prior))
        return self

    def param(self, name, prior, *, transform=None):
        """Compatibility alias for :meth:`prior`.

        New code should use ``model.prior(name, distribution)``.  The alias is
        kept while the refreshed API settles so existing model declarations do
        not fail abruptly.
        """

        return self.prior(name, prior, transform=transform)

    def fixed(self, name, value):
        name = str(name)
        if any(item.name == name for item in self._parameters):
            raise ValueError(f"sampled parameter {name!r} cannot also be fixed")
        self._fixed[name] = value
        return self

    def reparam(self, _targets):
        raise AttributeError(
            "BayesModel.reparam() was removed: moasarc owns the supported HMC "
            "charts. Select parallax/orbit options through ParameterizationConfig."
        )

    def guard(self, fn):
        if not callable(fn):
            raise TypeError("guard must be callable")
        self._guards.append(fn)
        return fn

    def factor(self, fn=None, *, priority=10):
        """Add an arbitrary joint log-density factor to the model."""

        if fn is None:
            return lambda decorated: self.factor(decorated, priority=priority)
        self._terms.append(_CallableTerm(fn, priority=priority, label="factor"))
        return fn

    def galactic_prior(self, provider, *, priority=200):
        """Activate the physical/Galactic model route.

        ``provider`` must expose ``names`` and a pure ``log_density(values)``
        method.  The provider is evaluated as part of the HMC target after
        all physical model values have been decoded.  Calling this method is
        intentionally an early declaration: the complete GAPMOE-style route
        is checked at compilation, once photometry, the conditional
        ``theta_star`` relation, and the likelihood have been assembled.
        """

        from .galactic import _GalacticPriorTerm

        if self._galactic_prior_term is not None:
            raise RuntimeError("galactic_prior is already configured")
        existing_likelihood = getattr(self._pending_light_curve, "likelihood", None)
        if existing_likelihood == "profile":
            raise ValueError(
                "galactic_prior requires likelihood('gaussian'); profile "
                "likelihoods cannot carry the physical Galactic route"
            )
        term = _GalacticPriorTerm(provider, priority=priority)
        self._galactic_prior_term = term
        self._terms.append(
            _ObjectTerm(term, priority=priority, label="galactic_prior")
        )
        return self

    def _validate_configuration(self):
        """Validate requirements that depend on the complete model assembly."""

        if self.microlensing.orbital_motion != "static":
            if not self._theta_star_configured:
                raise ValueError(
                    "orbital_motion requires a registered theta_star relation "
                    "(moasarc's LOM chart is physically anchored: parallax + "
                    "theta_star + a galactic_prior are mandatory together); "
                    "use @model.theta_star before model.compile()"
                )
            if self._galactic_prior_term is None:
                raise ValueError(
                    "orbital_motion requires model.galactic_prior(provider); "
                    "moasarc's LOM chart is physically anchored and is never "
                    "sampled with a bare kinematic prior on q1/q2/ds"
                )

        if self._galactic_prior_term is None:
            return
        if not self._theta_star_configured:
            raise ValueError(
                "galactic_prior requires a registered theta_star relation; "
                "use @model.theta_star before model.compile()"
            )
        photometry = self._photometry_spec
        if photometry is None or photometry.get("source") is None:
            raise ValueError(
                "galactic_prior requires model.photometry(reference='<dataset>')"
            )
        likelihood = getattr(self._pending_light_curve, "likelihood", None)
        if likelihood != "gaussian":
            raise ValueError(
                "galactic_prior requires likelihood('gaussian') with joint "
                "source and blend fluxes"
            )

    def likelihood(self, arg=None, *, priority=100, **options):
        if arg is None:
            return lambda decorated: self.likelihood(decorated, priority=priority)
        if isinstance(arg, str):
            if self.data is None:
                raise RuntimeError("named light-curve likelihoods require model data")
            name = arg.lower().replace("-", "_")
            if "flux" in options:
                raise TypeError(
                    "flux= was removed; use likelihood='profile' for linear "
                    "profiling or likelihood='gaussian' for joint sampling"
                )
            if name == "profile" and self._galactic_prior_term is not None:
                raise ValueError(
                    "galactic_prior requires likelihood('gaussian'); profile "
                    "likelihoods cannot carry the physical Galactic route"
                )
            if name == "student_t":
                raise NotImplementedError(
                    "student_t is reserved for the joint-flux likelihood; "
                    "its HMC implementation has not been migrated yet"
                )
            gp_options = {}
            if name == "gp":
                kernel = options.pop("kernel", "matern32")
                if not isinstance(kernel, str) or not kernel.strip():
                    raise TypeError("gp kernel must be a non-empty string")
                gp_options = {
                    "kernel": kernel,
                    "common_latent": bool(options.pop("common_latent", True)),
                    "source_magnified": bool(options.pop("source_magnified", True)),
                    "jitter": float(options.pop("jitter", 0.0)),
                }
            if name not in {"profile", "gaussian", "gp"}:
                raise ValueError(
                    "likelihood must be 'profile', 'gaussian', 'student_t', or 'gp'"
                )
            if "base" in options:
                raise TypeError(
                    "base= was removed; use model.photometry(reference=...)"
                )
            if "reference" in options:
                raise TypeError(
                    "reference belongs to model.photometry(), not likelihood()"
                )
            if "noise" in options:
                raise TypeError("noise= is not a public likelihood option")
            if self._pending_light_curve is not None:
                factory = getattr(self._pending_light_curve, "likelihood", None)
                if not callable(factory):
                    raise RuntimeError("the model already has a light-curve likelihood")
                built = factory(likelihood=name, data=self.data, **options)
            else:
                from .lightcurve import LightCurveLikelihood
                from .priors import LogFlat
                photometry = self._photometry_spec
                if name == "profile":
                    if photometry is not None and photometry["source"] is not None:
                        raise ValueError(
                            "profile likelihoods do not use joint photometry; "
                            "remove it or choose likelihood='gaussian'"
                        )
                    flux_parameters = {
                        f"{prefix}_{dataset}"
                        for dataset in self.dataset_names
                        for prefix in ("Fs", "Fb")
                    }
                    declared = flux_parameters & (
                        set(self.param_names) | set(self._fixed)
                    )
                    if declared:
                        raise ValueError(
                            "profile likelihoods must not declare flux parameters: "
                            + ", ".join(sorted(declared))
                        )
                    built = LightCurveLikelihood(
                        self.data,
                        engine=self.engine,
                        microlensing=self.microlensing,
                        numerics=self._hmc_numerics(),
                        likelihood=name,
                        curves=self._likelihood_terms(),
                    )
                else:
                    if photometry is None or photometry["source"] is None:
                        raise ValueError(
                            "joint Gaussian likelihoods require "
                            "model.photometry(reference='<dataset>')"
                        )
                    source = photometry["source"]
                    source_prior = LogFlat()
                    from .priors import Flat

                    blend_prior = Flat()
                    for dataset in self.dataset_names:
                        if f"Fs_{dataset}" not in self.param_names:
                            self.prior(f"Fs_{dataset}", source_prior)
                        if f"Fb_{dataset}" not in self.param_names:
                            self.prior(f"Fb_{dataset}", blend_prior)
                    photometry["noise"].register(self, self.dataset_names)
                    self._source_flux_chart = {
                        "reference": f"Fs_{source.reference}",
                        "names": tuple(
                            f"Fs_{dataset}" for dataset in self.dataset_names
                        ),
                    }
                    if name == "gp":
                        from .gp import _ResidualGPTerm

                        built = _ResidualGPTerm(
                            self.data,
                            curves=self._likelihood_terms(),
                            reference=source.reference,
                            noise=photometry["noise"],
                            **gp_options,
                        )
                        for hyper, hyper_prior in built.hyper_priors().items():
                            if hyper not in self.param_names and hyper not in self._fixed:
                                self.prior(hyper, hyper_prior)
                    else:
                        built = LightCurveLikelihood(
                            self.data,
                            engine=self.engine,
                            microlensing=self.microlensing,
                            numerics=self._hmc_numerics(),
                            likelihood=name,
                            reference=source.reference,
                            _noise=photometry["noise"],
                            curves=self._likelihood_terms(),
                        )
                self._pending_light_curve = built
            self._likelihood_configured = True
            self._terms.append(
                _ObjectTerm(built, priority=priority, label="light_curve_likelihood")
            )
            return built
        if callable(arg):
            if self._likelihood_configured:
                raise RuntimeError("the model already has a likelihood")
            self._terms.append(_CallableTerm(arg, priority=priority, label="likelihood"))
            self._likelihood_configured = True
            return arg
        return self.add_engine(arg, priority=priority)

    def add_engine(self, component, *, priority=100):
        if getattr(component, "likelihood", None) == "gaussian":
            self._source_flux_chart = {
                "reference": f"Fs_{component.reference}",
                "names": tuple(f"Fs_{dataset.name}" for dataset in component.data),
            }
        self._terms.append(_ObjectTerm(component, priority=priority))
        return component

    @property
    def param_names(self):
        return [item.name for item in self._parameters]

    def n_params(self):
        return len(self._parameters)

    @property
    def dimension(self):
        return self.n_params()

    def compile(
        self,
        *,
        parameterization="auto",
        conditional_parallax=None,
        initial_values=None,
        whitening=None,
        jit=True,
    ):
        from .target import CompiledTarget

        self._validate_configuration()
        if initial_values is not None and not isinstance(initial_values, Mapping):
            raise TypeError("initial_values must be a mapping")
        # Explicit low-level compile values are used by the NUTS runner and
        # remain available for direct target construction.
        effective_initial = dict(initial_values or {})
        return CompiledTarget(
            self,
            parameterization=parameterization,
            conditional_parallax=conditional_parallax,
            initial_values=effective_initial,
            whitening=whitening,
            jit=jit,
        )

    def nuts(self, config=None, *, init_param=None, **options):
        from .hmc import NUTS

        if init_param is not None:
            options["init_param"] = init_param
        return NUTS(self, config=config, **options).run()

    sample = nuts


__all__ = ["BayesModel", "EvaluationContext", "LightCurvePrediction"]
