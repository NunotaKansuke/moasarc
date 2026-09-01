"""Composable, backend-neutral Bayesian inference."""

from . import obs
from . import optimize
from ._moasarc import sample
from .accelerators import (
    JaxComponent,
    JaxProblem,
    NativeMagnificationJaxBridge,
    as_jax_array,
)
from .chain import HDF5Backend, load_chain, materialize_physical, save_chain
from .backends import available_engines
from .lightcurve import Dataset, LightCurveLikelihood
from .laps import ShellFlowConfig, ShellFlowReference, build_lightcurve_reference
from .profile_box import InvariantCoordinates, ProfileBoxConfig, build_profile_box, save_profile_box
from .variational_reference import TemperedVariationalMixtureReference, VariationalReference
from .model import EvaluationContext, LightCurvePrediction, Model, Reparameterization
from .obs import Event, LightCurveData, Site, SkyCoord
from .parallel import ProcessPoolProblem
from .physics import LimbDarkening, Microlensing, Numerics
from .priors import Flat, LogFlat, LogUniform, Normal, Prior, Uniform
from .transforms import Identity, Log

__all__ = [
    "Dataset",
    "EvaluationContext",
    "Event",
    "Flat",
    "Identity",
    "HDF5Backend",
    "JaxComponent",
    "JaxProblem",
    "NativeMagnificationJaxBridge",
    "as_jax_array",
    "LightCurveLikelihood",
    "InvariantCoordinates",
    "ProfileBoxConfig",
    "ShellFlowConfig",
    "ShellFlowReference",
    "LightCurvePrediction",
    "LightCurveData",
    "LimbDarkening",
    "Log",
    "LogFlat",
    "LogUniform",
    "Model",
    "Microlensing",
    "Numerics",
    "Normal",
    "Prior",
    "ProcessPoolProblem",
    "Reparameterization",
    "Uniform",
    "VariationalReference",
    "TemperedVariationalMixtureReference",
    "Site",
    "SkyCoord",
    "available_engines",
    "build_lightcurve_reference",
    "build_profile_box",
    "optimize",
    "obs",
    "load_chain",
    "materialize_physical",
    "sample",
    "save_chain",
    "save_profile_box",
]
