"""Bayesian model declarations for moasarc's HMC compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from types import MappingProxyType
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
    diagnostics: Any = None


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


class BayesModel:
    """A Bayesian model compiled into moasarc-managed HMC charts.

    ``Event`` and the required ``MicrolensModel`` describe what is observed
    and how a microlensing curve is generated.  This class adds the Bayesian pieces:
    physical parameters, priors, photometry, likelihoods, and
    conditional relations. Scalar support transforms and supported coupled
    microlensing parameterizations are selected at compile/run time by moasarc.

    ``microlensing`` is deliberately a required keyword.  The Bayesian model
    must carry an explicit physical-curve configuration; it never creates an
    implicit static model on the caller's behalf.
    """

    def __init__(
        self,
        engine=None,
        *,
        light_curve=None,
        event=None,
        data=None,
        event_or_data=None,
        microlensing,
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
        if not isinstance(microlensing, MicrolensModel):
            raise TypeError(
                "BayesModel requires microlensing=moasarc.MicrolensModel(...); "
                "it must be a moasarc.MicrolensModel instance"
            )
        if numerics is not None and not isinstance(numerics, (Numerics, Mapping)):
            raise TypeError("numerics must be Numerics or a dataset-name mapping of Numerics")

        self.event = supplied if isinstance(supplied, Event) else None
        self.data = supplied
        self.microlensing = microlensing
        self.numerics = MappingProxyType(dict(numerics)) if isinstance(numerics, Mapping) else (numerics or Numerics())
        self.engine = engine if isinstance(engine, Engine) else Engine(engine or "lcbinint")
        self.engine_name = self.engine.name
        self._pending_light_curve = (
            light_curve if light_curve is not None
            else (None if engine is None or isinstance(engine, (str, Engine)) else engine)
        )
        self._parameters: list[_Parameter] = []
        self._fixed: dict[str, Any] = {}
        self._guards = []
        self._terms = []
        self._quantities = ()
        self._source_flux_chart = None
        self._photometry_spec = None
        self._likelihood_configured = False
        self._microlensing_curves = None
        self._prepared_configuration = None
        self._preparation_reports = {}
        self._galactic_prior_term = None
        self._theta_star_configured = False
        self._theta_star_provider_owned = False
        self._inference_interface = None
        self._parallax_amplitude_bounds = None
        # Kept empty so stale integrations fail explicitly in CompiledTarget.
        self._reparams = []

    @property
    def magnification_engine(self):
        return self._pending_light_curve or self.engine

    def _microlensing_terms(self):
        from .physics import _datasets
        if self.data is None:
            raise RuntimeError("model predictions require configured Event data")
        sky = getattr(self.data, 'sky', None)
        sky_key = None if sky is None else (sky.ra_deg, sky.dec_deg)
        def site_key(dataset):
            site = dataset.site
            return None if site is None else (site.kind, site.lat_deg, site.lon_deg, id(site.table))
        configuration = (tuple(id(value) for value in (self.data, self.engine, self.microlensing, self.numerics)),
                         tuple((id(dataset), id(dataset.time), dataset.name, dataset.limb_darkening, site_key(dataset))
                               for dataset in _datasets(self.data)), sky_key)
        if self._prepared_configuration is not None and configuration != self._prepared_configuration:
            raise RuntimeError("model data/engine/numerics changed after preparation; construct a new BayesModel so prediction and likelihood use the same configuration")
        if self._microlensing_curves is None:
            self._microlensing_curves = self.microlensing.curves(
                self.data,
                engine=self.engine,
                numerics=self.numerics,
            )
            self._prepared_configuration = configuration
        return self._microlensing_curves

    def predict(self, values, *, diagnostics=False):
        """Return deterministic light-curve predictions without compiling HMC."""

        return self.microlensing.predict(
            self.data,
            values,
            curves=self._microlensing_terms(),
            diagnostics=diagnostics,
        )

    def prepare(self, values):
        """Prepare engine-owned curve plans for concrete physical values.

        The operation is explicit for ordinary uniform-source curves and for
        curves configured with ``execution='prepared'``.  The normal
        limb-darkened ``batch``/``auto`` route uses the backend's native
        per-epoch dispatcher directly; it does not need a separate calibration
        pass.  VBM adaptive curves retain per-primal route selection, while
        the corresponding JVP holds that route fixed locally.
        """

        if not isinstance(values, Mapping):
            raise TypeError("preparation values must be a mapping")
        if self._microlensing_curves is None:
            if self.data is None:
                return {}
            terms = self._microlensing_terms()
        else:
            terms = self._microlensing_curves
        reports = {}
        for term in terms:
            prepare = getattr(term.curve, "prepare", None)
            if prepare is None:
                continue
            reports[term.data.name] = prepare(values, times=term.data.time)
        self._preparation_reports = reports
        return dict(reports)

    def photometry(
        self,
        *,
        reference,
        noise=None,
        flux_parameterization="baseline_source",
        sampled_flux=None,
    ):
        """Attach joint photometry using one reference dataset.

        The observed arrays remain owned by :class:`Event`.  This method only
        declares which dataset anchors the internal source-flux ratios.  The
        Joint Gaussian photometry has no implicit source-flux, blend-flux, or
        noise priors. Each named variable must be explicitly declared or fixed
        before ``likelihood('gaussian')``.  ``noise='absolute_ratio'`` enables
        the dataset-local absolute-error-scale/floor-ratio parameterization;
        the default retains the legacy ``log_k_<dataset>`` route.  By default,
        moasarc samples the HMC flux chart as ``(Fs, Fbase)``
        while exposing the physical blend flux ``Fb = Fbase - Fs`` to the
        likelihood and downstream model terms.  The explicit
        ``flux_parameterization='independent'`` value is retained only as a
        compatibility escape hatch for old targets.

        ``noise='marginal'`` selects the marginal likelihood: blend flux, error
        scale and additive floor are integrated out for every dataset, and the
        source flux is integrated too except for the datasets named in
        ``sampled_flux`` (the ones a ``theta_star`` relation needs), whose
        ``Fs_<dataset>`` stay sampled parameters.
        """

        from .photometry import (
            PhotometricNoiseConfig,
            _PhotometricNoise,
            _SourcePhotometry,
        )

        if self.data is None:
            raise RuntimeError("model.photometry() requires configured Event data")
        if self._likelihood_configured:
            raise RuntimeError(
                "photometry must be configured before the light-curve likelihood"
            )
        if self._photometry_spec is not None:
            raise RuntimeError("photometry has already been configured")
        names = tuple(self.dataset_names)
        source = _SourcePhotometry(
            reference,
            flux_parameterization=flux_parameterization,
        )
        source.validate(names)
        if isinstance(noise, str) and noise.lower() == "marginal":
            sampled = tuple(str(name) for name in (sampled_flux or ()))
            unknown = [name for name in sampled if name not in names]
            if unknown:
                raise ValueError(
                    "sampled_flux datasets are not present: " + ", ".join(unknown)
                )
            self._photometry_spec = {
                "source": source,
                "noise": None,
                "marginal": True,
                "sampled_flux": sampled,
            }
            return self
        if sampled_flux is not None:
            raise TypeError("sampled_flux is only used with noise='marginal'")
        if noise is None:
            noise_config = PhotometricNoiseConfig()
        elif isinstance(noise, PhotometricNoiseConfig):
            noise_config = noise
        elif isinstance(noise, str):
            noise_config = PhotometricNoiseConfig(noise)
        else:
            raise TypeError(
                "noise must be None, a string, or PhotometricNoiseConfig"
            )
        self._photometry_spec = {
            "source": source,
            # Marker: Gaussian assembly consumes explicit noise parameters;
            # unlike the profile route it must not silently create a prior.
            "noise": _PhotometricNoise(noise_config, explicit=True),
        }
        return self

    @property
    def _flux_dataset_names(self):
        """Datasets whose ``Fs`` is a sampled parameter of the light-curve model."""

        spec = self._photometry_spec
        if spec is not None and spec.get("marginal"):
            return list(spec["sampled_flux"])
        return self.dataset_names

    def theta_star(self, relation=None, *, name="theta_star", provider_owned=False):
        """Add a sampled angular source radius and a supplied relation.

        ``theta_star`` is not assigned an independent user prior.  Instead,
        moasarc samples the positive physical quantity and adds the conditional
        density ``p(theta_star | Fs)`` supplied by the selected relation.  The
        relation is explicit so dataset-specific calibration and dereddening
        cannot be silently guessed.  A callable relation receives a mapping
        keyed by the exact :class:`LightCurveData` names and returns
        ``(log_centre, log_sigma)`` in natural-log space.

        A general relation may instead implement log_radius_density(log_theta_mas,
        source_flux), normalized with respect to d ln(theta_star / mas).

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
        if provider_owned and relation is not None:
            raise TypeError("provider-owned theta_star cannot also use a surface-brightness relation")
        if not provider_owned:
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
        if provider_owned:
            # The internal LogFlat is a support measure: its physical -log(theta)
            # cancels the positive sampler-chart Jacobian, leaving a provider
            # term declared with respect to d log(theta) exactly once.
            self._theta_star_provider_owned = True
        else:
            component = _ThetaStarTerm(
                selected,
                name=name,
                dataset_names=self._flux_dataset_names,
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
            report = diagnostics(reset=reset)
            if self._microlensing_curves is not None:
                report = dict(report, datasets=self._engine_configurations())
            return report
        if self.data is not None:
            configurations = self._engine_configurations()
            return {"engines": {name: value["engine"] for name, value in configurations.items()},
                    "datasets": configurations}
        return {}

    def _engine_configurations(self):
        return {term.data.name: (term.curve.configuration() if hasattr(term.curve, "configuration")
                                else {"engine": term.curve.name, "execution": "legacy"})
                for term in self._microlensing_terms()}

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

    def uniform_parallax_amplitude(self, lower=0.0, upper=2.0):
        """Declare a uniform amplitude and isotropic direction. The default [0, 2] uses Gaussian latent coordinates."""
        import math
        import jax.numpy as jnp
        from .priors import Flat

        lower, upper = float(lower), float(upper)
        if not (0 <= lower < upper and math.isfinite(upper)):
            raise ValueError("parallax amplitude requires 0 <= lower < upper < infinity")
        if {"piEN", "piEE"} & (set(self.param_names) | set(self._fixed)):
            raise ValueError("uniform_parallax_amplitude declares both piEN and piEE")
        self.prior("piEN", Flat())
        self.prior("piEE", Flat())
        self._parallax_amplitude_bounds = (lower, upper)
        normalization = math.log(2 * math.pi) + math.log(upper - lower)

        def parallax_support(piEN, piEE):
            amplitude = jnp.hypot(piEN, piEE)
            return (amplitude >= lower) & (amplitude <= upper)

        def parallax_density(piEN, piEE):
            amplitude = jnp.hypot(piEN, piEE)
            return jnp.where(parallax_support(piEN, piEE) & (amplitude > 0),
                             -normalization - jnp.log(amplitude), -jnp.inf)

        if lower > 0:
            self.guard(parallax_support)
        self._terms.append(_CallableTerm(parallax_density, priority=10, label="uniform_parallax_amplitude"))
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

    def galactic_prior(
        self, provider, *, physical_adapter=None, priority=200, derived_priors=None,
        orbit_prior=None, source_from_provider=False, source_photometry=None,
        calibrations=None, source_context=None,
    ):
        """Activate the physical/Galactic model route.

        ``provider`` must expose ``names`` and a pure ``log_density(values)``
        method.  If ``physical_adapter`` is supplied, it owns the named
        sampler/light-curve-to-physical map and its Jacobian; the provider is
        evaluated only on the resulting final physical values.  This keeps a
        gapmoe-backed provider as a density service rather than a second
        parameterization layer.  Calling this method is intentionally an
        early declaration: the complete route is checked at compilation, once
        photometry, the conditional ``theta_star`` relation, and the
        likelihood have been assembled.

        ``derived_priors`` maps names of decoded physical quantities (adapter
        outputs, e.g. ``"orbital_radi"``) to priors evaluated on them.
        ``orbit_prior`` (e.g. :class:`KeplerOrbitPrior`) is a joint factor on
        the decoded orbit, such as a time-uniform phase and uniform
        eccentricity.

        Pass a gapmoe Model with source_photometry="conditional" or "joint_cmd"
        and band calibrations to choose the source-flux measure at inference.
        A conditional provider requires separate proper priors for sampled fluxes.
        With source_from_provider=True, call photometry first. A joint provider
        supplies the two calibrated flux densities and the log angular-radius
        density. This registers their sampling measures together.

        For a parallax route, a directly attached gapmoe Model gets its
        reference velocity from this model's event and fixed parallax frame.
        """

        from .galactic import _GalacticPriorTerm, _check_reference_velocity

        if self._galactic_prior_term is not None:
            raise RuntimeError("galactic_prior is already configured")
        existing_likelihood = getattr(self._pending_light_curve, "likelihood", None)
        if existing_likelihood == "profile":
            raise ValueError(
                "galactic_prior requires likelihood('gaussian'); profile "
                "likelihoods cannot carry the physical Galactic route"
            )
        if source_photometry is None and callable(getattr(provider, "moasarc_prior", None)):
            source_photometry = "conditional"
        if source_photometry is not None:
            if source_photometry not in ("conditional", "joint_cmd"):
                raise ValueError("source_photometry must be conditional or joint_cmd")
            describe = getattr(provider, "provider_metadata", None)
            if physical_adapter is None and self.microlensing.parallax and callable(describe):
                metadata = describe()
                required_context = metadata.get("required_context", {}) if isinstance(metadata, Mapping) else {}
                if required_context.get("vEarth") is not None:
                    source_context = dict(source_context or {})
                    if source_context.get("vEarth") is None:
                        source_context["vEarth"] = self.microlensing.reference_velocity(self.data)
            provider = provider.moasarc_prior(
                mode=source_photometry, calibrations=calibrations,
                theta_star_owned=source_from_provider, context=source_context,
            )
        elif calibrations is not None or source_context is not None:
            raise ValueError("calibrations and source_context require source_photometry")
        term = _GalacticPriorTerm(
            provider,
            physical_adapter=physical_adapter,
            priority=priority,
            derived_priors=derived_priors,
            orbit_prior=orbit_prior,
        )
        if physical_adapter is None and self.microlensing.parallax and term.reference_velocity is not None:
            _check_reference_velocity(self.microlensing, self.data, term.reference_velocity)
        if source_from_provider:
            from .priors import CmdFluxSupport

            if not term.provider_metadata.get("theta_star_owned"):
                raise ValueError("source_from_provider requires a provider owning theta_star")
            if (term.provider_metadata.get("theta_star_measure") != "log"
                    or term.provider_metadata["units"].get("theta_star") != "mas"):
                raise ValueError("source_from_provider requires density in log(theta_star / mas)")
            if self._photometry_spec is None or self._likelihood_configured:
                raise ValueError("configure photometry before source_from_provider and likelihood after it")
            fluxes = term.calibration_flux_names
            if set(fluxes) != {f"Fs_{dataset}" for dataset in self._flux_dataset_names}:
                raise ValueError("calibrated fluxes must match the sampled photometry datasets")
            required = {"theta_star", *fluxes}
            if not required.issubset(term.names) or required.intersection(term.physical_output_names):
                raise ValueError("the joint provider must consume theta_star and both sampled fluxes")
            managed = required if term.mode == "joint_cmd" else {"theta_star"}
            if self._theta_star_configured or managed.intersection((*self.param_names, *self._fixed)):
                raise ValueError("source_from_provider requires undeclared source fluxes and theta_star")
            self.theta_star(provider_owned=True)
            if term.mode == "joint_cmd":
                for flux in fluxes:
                    self.prior(flux, CmdFluxSupport())
        self._galactic_prior_term = term
        if physical_adapter is not None:
            # An adapted Galactic state can be outside physical support before
            # the provider or the photometric likelihood is evaluated.  Register
            # that cheap support predicate as a target-level guard so invalid
            # HMC proposals do not run the expensive downstream terms.
            self.guard(term.support)
        self._terms.append(
            _ObjectTerm(term, priority=priority, label="galactic_prior")
        )
        return self

    def _validate_configuration(self):
        """Validate requirements that depend on the complete model assembly."""

        if self._galactic_prior_term is None:
            return
        provider_meta = self._galactic_prior_term.provider_metadata
        term = self._galactic_prior_term
        if term.physical_adapter is None and self.microlensing.parallax and term.reference_velocity is not None:
            from .galactic import _check_reference_velocity

            _check_reference_velocity(self.microlensing, self.data, term.reference_velocity)
        provider_owns_theta = bool(provider_meta.get("theta_star_owned", False))
        if provider_owns_theta and provider_meta["mode"] == "conditional" and provider_meta.get("theta_star_measure") != "log":
            raise ValueError(
                "provider-owned radius requires a density in log(theta_star / mas)"
            )
        if not self._theta_star_configured:
            raise ValueError("galactic_prior requires theta_star configuration")
        if provider_owns_theta and not getattr(self, "_theta_star_provider_owned", False):
            raise ValueError("gapmoe-owned theta_star requires model.theta_star(provider_owned=True)")
        if not provider_owns_theta and getattr(self, "_theta_star_provider_owned", False):
            raise ValueError("provider-owned theta_star was requested but provider does not own it")
        if provider_meta["mode"] == "conditional" and getattr(self, "_flux_integrated", False):
            pass
        elif provider_meta["mode"] == "conditional":
            flux_names = [f"Fs_{dataset}" for dataset in self._flux_dataset_names]
            priors = {parameter.name: parameter.prior for parameter in self._parameters}
            improper = [name for name in flux_names if name not in priors or type(priors[name]).__name__ in {"LogFlat", "Flat", "CmdFluxSupport"}]
            if improper:
                raise ValueError("conditional Galactic provider requires separate proper Fs priors: " + ", ".join(improper))
        else:
            from .priors import CmdFluxSupport

            expected_fluxes = {f"Fs_{dataset}" for dataset in self._flux_dataset_names}
            calibrated_fluxes = set(self._galactic_prior_term.calibration_flux_names)
            if calibrated_fluxes != expected_fluxes:
                raise ValueError(
                    "joint_cmd Galactic provider calibration must map exactly the "
                    "joint-photometry source fluxes; dataset labels are not bands"
                )
            priors = {parameter.name: parameter.prior for parameter in self._parameters}
            conflicting = [
                name for name in sorted(calibrated_fluxes)
                if not isinstance(priors.get(name), CmdFluxSupport)
            ]
            if conflicting:
                raise ValueError(
                    "joint_cmd source fluxes must use CmdFluxSupport, not an "
                    "independent Fs/CMD prior: " + ", ".join(conflicting)
                )
        photometry = self._photometry_spec
        if photometry is None or photometry.get("source") is None:
            raise ValueError(
                "galactic_prior requires model.photometry(reference='<dataset>')"
            )
        likelihood = getattr(self._pending_light_curve, "likelihood", None)
        if likelihood not in {"gaussian", "marginal"}:
            raise ValueError(
                "galactic_prior requires likelihood('gaussian') with joint "
                "source and blend fluxes, or likelihood('marginal')"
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
            if name == "gp":
                kernel = options.pop("kernel", "sho")
                if not isinstance(kernel, str) or not kernel.strip():
                    raise TypeError("gp kernel must be a non-empty string")
                raise NotImplementedError(
                    f"gp likelihood with kernel={kernel!r} is reserved but its "
                    "HMC implementation has not been migrated yet"
                )
            if name not in {"profile", "gaussian", "marginal"}:
                raise ValueError(
                    "likelihood must be 'profile', 'gaussian', 'marginal', "
                    "'student_t', or 'gp'"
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
                from .lightcurve import (
                    LightCurveLikelihood,
                    MarginalLightCurveLikelihood,
                )
                photometry = self._photometry_spec
                if name == "marginal":
                    if photometry is None or not photometry.get("marginal"):
                        raise ValueError(
                            "likelihood('marginal') requires "
                            "model.photometry(reference=..., noise='marginal')"
                        )
                    sampled = tuple(photometry["sampled_flux"])
                    integrate = options.get("flux_nodes") is not None
                    declared = set(self.param_names) | set(self._fixed)
                    missing = [f"Fs_{item}" for item in sampled
                               if f"Fs_{item}" not in declared and not integrate]
                    if missing:
                        raise ValueError(
                            "marginal likelihood requires explicit priors or "
                            "fixed values for: " + ", ".join(missing)
                        )
                    stray = sorted(
                        f"{prefix}_{dataset}"
                        for dataset in self.dataset_names
                        for prefix in ("Fs", "Fb")
                        if f"{prefix}_{dataset}" in declared
                        and not (prefix == "Fs" and dataset in sampled and not integrate)
                    )
                    if stray:
                        raise ValueError(
                            "marginal likelihood integrates these fluxes out; "
                            "do not declare them: " + ", ".join(stray)
                        )
                    if integrate:
                        from .theta import _ThetaStarTerm

                        theta = [
                            item for item in self._terms
                            if isinstance(getattr(item, "component", None),
                                          _ThetaStarTerm)
                        ]
                        if len(theta) != 1:
                            raise ValueError(
                                "flux_nodes requires model.theta_star(relation) "
                                "before likelihood('marginal')"
                            )
                        # The relation term moves into the likelihood, which
                        # integrates the sampled fluxes jointly with it.
                        self._terms.remove(theta[0])
                        options["theta_term"] = theta[0].component
                        self._flux_integrated = True
                    built = MarginalLightCurveLikelihood(
                        self.data,
                        sampled_flux=sampled,
                        engine=self.engine,
                        microlensing=self.microlensing,
                        numerics=self.numerics,
                        curves=self._microlensing_terms(),
                        **options,
                    )
                elif name == "profile":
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
                    shared = tuple(options.pop("shared_source", ()))
                    declared.difference_update(f"Fs_{dataset}" for dataset in shared)
                    if declared:
                        raise ValueError(
                            "profile likelihoods must not declare flux parameters: "
                            + ", ".join(sorted(declared))
                        )
                    built = LightCurveLikelihood(
                        self.data,
                        engine=self.engine,
                        microlensing=self.microlensing,
                        numerics=self.numerics,
                        likelihood=name,
                        shared_source=shared,
                        curves=self._microlensing_terms(),
                    )
                else:
                    if photometry is None or photometry["source"] is None:
                        raise ValueError(
                            "joint Gaussian likelihoods require "
                            "model.photometry(reference='<dataset>')"
                        )
                    if photometry.get("marginal"):
                        raise ValueError(
                            "model.photometry(noise='marginal') requires "
                            "likelihood('marginal')"
                        )
                    source = photometry["source"]
                    flux_required = tuple(
                        f"{prefix}_{dataset}"
                        for dataset in self.dataset_names
                        for prefix in ("Fs", "Fb")
                    )
                    required = flux_required + photometry["noise"].required_parameters(
                        self.dataset_names
                    )
                    declared = set(self.param_names) | set(self._fixed)
                    missing = [item for item in required if item not in declared]
                    if missing:
                        raise ValueError(
                            "joint Gaussian likelihood requires explicit priors or "
                            "fixed values for: " + ", ".join(missing)
                        )
                    self._source_flux_chart = {
                        "reference": f"Fs_{source.reference}",
                        "names": tuple(
                            f"Fs_{dataset}" for dataset in self.dataset_names
                        ),
                        "flux_parameterization": source.flux_parameterization,
                        "blend_names": tuple(
                            f"Fb_{dataset}" for dataset in self.dataset_names
                        ),
                    }
                    built = LightCurveLikelihood(
                        self.data,
                        engine=self.engine,
                        microlensing=self.microlensing,
                        numerics=self.numerics,
                        likelihood=name,
                        reference=source.reference,
                        flux_parameterization=source.flux_parameterization,
                        _noise=photometry["noise"],
                        curves=self._microlensing_terms(),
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

    def add_engine(self, component, *, priority=100, label=None):
        if getattr(component, "likelihood", None) == "gaussian":
            self._source_flux_chart = {
                "reference": f"Fs_{component.reference}",
                "names": tuple(f"Fs_{dataset.name}" for dataset in component.data),
                "flux_parameterization": getattr(
                    component, "flux_parameterization", "baseline_source"
                ),
                "blend_names": tuple(
                    f"Fb_{dataset.name}" for dataset in component.data
                ),
            }
        self._terms.append(_ObjectTerm(component, priority=priority, label=label))
        return component

    @property
    def param_names(self):
        return [item.name for item in self._parameters]

    def n_params(self):
        return len(self._parameters)

    @property
    def dimension(self):
        return self.n_params()

    def _default_orbit_priors(self, parameterization):
        """Flat priors for undeclared orbit-adapter sampler coordinates.

        With a Galactic prior the physical density lives on the decoded
        coordinates: p(DS, mu, ...) comes from the Galactic density and the
        eccentricity prior from the adapter's own Jacobian, which is already in
        the decoded log-determinant.  Any additional prior on the raw orbit
        coordinates would be counted twice, so the default is flat.
        """

        adapter = getattr(parameterization, "orbit_adapter", None)
        if adapter is None or self._galactic_prior_term is None:
            return
        from .priors import Flat

        declared = {item.name for item in self._parameters} | set(self._fixed)
        for name in adapter.sampler_coordinate_names:
            if name not in declared:
                self._parameters.append(_Parameter(name, Flat()))

    def compile(
        self,
        *,
        parameterization="auto",
        conditional_parallax=None,
        initial_values=None,
        jit=True,
    ):
        from .target import CompiledTarget

        self._validate_configuration()
        self._default_orbit_priors(parameterization)
        if self._microlensing_curves is not None:
            self._microlensing_terms()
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
            jit=jit,
        )

    @property
    def inference(self):
        """Unified optimization, approximation, and sampling interface."""

        if self._inference_interface is None:
            from .inference import Inference

            self._inference_interface = Inference(self)
        return self._inference_interface

    def prepare_cadence(
        self, pilots=(), tolerance=3e-6, *, proposal_engine=None,
        proposal_numerics=None, max_gap=0.12, share_nodes=False, block_rows=256,
        target=None, farfield=None, initialization="manual", **compile_options
    ):
        """Freeze photometric interpolation using physical pilot dictionaries.

        The compiled initial position is always included among the pilots.
        proposal_engine and proposal_numerics configure only node evaluations.
        Interpolation blocks never span a gap longer than max_gap days;
        pass ``float("inf")`` to let sparse smooth baselines share nodes.
        ``share_nodes`` evaluates one node set per group of datasets whose
        magnification coincides (same band and limb darkening, checked at the
        pilots), e.g. overlapping fields of one survey.
        ``block_rows`` is the initial block length in rows before bisection
        (8 nodes each at least); a large value lets the tolerance alone place
        the nodes.
        Call the returned object's sample() for exact-density corrected NUTS.
        """
        from .cadence import PhotometricCadence
        return PhotometricCadence(
            self, pilots, tolerance, compile_options, proposal_engine,
            proposal_numerics, max_gap, share_nodes, block_rows=block_rows,
            target=target, farfield=farfield, initialization=initialization,
        )

    def nuts(self, config=None, *, init_param=None, **options):
        """Compatibility shortcut for :meth:`model.inference.nuts`."""

        return self.inference.nuts(
            config=config,
            init_param=init_param,
            **options,
        )

    sample = nuts

    def smc(self, starts=None, config=None, **options):
        """Sample with :meth:`model.inference.smc`."""
        return self.inference.smc(starts=starts, config=config, **options)


__all__ = ["BayesModel", "EvaluationContext", "LightCurvePrediction"]
